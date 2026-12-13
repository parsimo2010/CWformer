"""Same-clock consistency for simulated changes in receiver conditions during training."""

import copy
from collections import Counter

import torch
import torch.nn.functional as F

from neural_decoder.survey_tempo import vary
from neural_decoder.train_field import pack


def reference(audio, clip, guide, tempo_rng, rate, front):
    """Match the random tempo map without advancing the main training sampler."""
    if clip.split != "train" or len(audio) != clip.frames or clip.rate != 8000:
        raise ValueError("Invalid consistency target")
    if rate:
        audio, _ = vary(audio, clip, guide, copy.deepcopy(tempo_rng), Counter(), rate)
    return front(audio, clip.rate)


def pack_reference(features, rows, shape):
    if len(features) != len(rows) or any(
        f.shape != row[0].shape for f, row in zip(features, rows)
    ):
        raise ValueError("Different clocks in paired reception")
    return pack([(x, y, s) for x, (_, y, s) in zip(features, rows)], pad_to=shape)[0]


def predict_reference(model, clean, limits):
    """An extra dropout-free training pass through the current weights."""
    prior = model.training
    try:
        with torch.no_grad():
            model.eval()
            return model.forward_features(clean, limits)[0].detach()
    finally:
        model.train(prior)


def smooth(prob, mask):
    # Binomial lowpass over five 20 ms frames. Disregard all padded values.
    values = prob * mask
    x = F.pad(values, (0, 0, 0, 0, 2, 2))
    result = x[:-4] + x[4:] + 4 * (x[1:-3] + x[3:-1]) + 6 * x[2:-2]
    return result / result.sum(dim=-1, keepdim=True).clamp_min(1.0)


def consistency(student, reference, lengths, counts):
    """Locally time-tolerant KL per supervised symbol, including gaps and omissions."""
    if student.shape != reference.shape or student.ndim != 3:
        raise ValueError("Different posterior shapes")
    if (
        not len(lengths) == student.size(1) == len(counts)
        or min(lengths) < 1
        or max(lengths) > student.size(0)
        or sum(counts) < 1
    ):
        raise ValueError("Invalid valid-frame or character counts")
    valid = torch.arange(student.size(0), device=student.device)[:, None] < torch.as_tensor(
        lengths, device=student.device
    )
    active = valid.unsqueeze(-1)
    source = smooth(reference.detach().float().exp(), active).clamp_min(1e-8)
    output = smooth(student.float().exp(), active).clamp_min(1e-8)
    kl = (source * (source.log() - output.log())).sum(-1)
    return (kl * valid).sum() / sum(counts)
