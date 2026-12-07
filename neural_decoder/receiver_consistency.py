"""Masked, paired-view acoustic training on original receiver audio with no transcript."""

import itertools
import math

import numpy as np
import torch

from neural_decoder.train_field import pack


def windows(channels):
    # Nonoverlapping windows cover every receiver setting, including rejected pseudo-labels.
    result = []
    for key, row in sorted(channels.items()):
        n = round(row["seconds"] * 8000)
        edges = np.linspace(0, n, math.ceil(n / 40000) + 1, dtype=int)
        result.extend(
            (key, int(a), int(b)) for a, b in itertools.pairwise(edges) if b - a >= 800
        )
    return result


def mask_time(features, rng):
    length = len(features)
    result = features.copy()
    for _ in range(max(1, round(length / 120))):
        n = min(length, int(rng.integers(4, 11)))
        i = int(rng.integers(length - n + 1))
        # Preserve the local receiver level. Hide the internal dot/dash edges of this interval.
        result[i : i + n] = features[max(0, i - 16) : min(length, i + n + 16)].mean(0)
    return result


def off_channel(rng, noise):
    floor = noise[rng.integers(len(noise))]
    n = min(40000, len(floor))
    start = int(rng.integers(len(floor) - n + 1))
    t = np.arange(n) / 8000
    # An unkeyed modulated carrier or beating pair on recorded receiver noise.
    pitch = rng.uniform(260, 1600)
    fm = rng.uniform(0, 4) * np.sin(2 * np.pi * rng.uniform(3, 44) * t)
    envelope = 1 - rng.uniform(0.15, 0.97) * np.sin(np.pi * rng.uniform(6, 44) * t) ** 2
    tone = envelope * np.cos(2 * np.pi * pitch * t + fm)
    return (floor[start : start + n] + rng.uniform(0.02, 0.35) * tone).astype(
        np.float32
    )


def masked_loss(
    model, teacher, frontend, clean_front, rf, sessions, seed, step, device, bf16, noise
):
    rng = np.random.default_rng(np.random.SeedSequence([seed, step, 331]))
    noisy, clean = [], []
    for i in range(4):
        if sessions is None:
            parent = rf.choose(rng, 6)
            a, b = rf.pair(parent, rng)
        else:
            # Interleave sources and sweep their training time in a shuffled, repeatable order.
            a, b = sessions.unlabeled((step // 4 - 1) * 4 + i)
        noisy.append((mask_time(frontend(a, 8000), rng), [], ""))
        clean.append((clean_front(b, 8000), [], ""))
    negative = sessions.negative(rng) if sessions is not None else None
    if negative is None:
        negative = off_channel(rng, noise)
    noisy.append((frontend(negative, 8000), [], ""))
    clean.append((clean_front(negative, 8000), [], ""))
    x, lengths, _, _ = pack(noisy, align=16)
    y, clean_lengths, _, _ = pack(clean, align=16)
    if lengths != clean_lengths:
        raise ValueError("Masked receiver views must share an acoustic time grid")
    # Evaluation mode disables training-only intermediate hooks and dropout. Gradients
    # through the student's acoustic model still flow for this supplementary objective.
    model.eval()
    try:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            with torch.no_grad():
                target = teacher.forward_features(y.to(device))[0].float().exp()
            prediction = model.forward_features(x.to(device))[0].float()
        valid = (
            torch.arange(len(target), device=device)[:, None]
            < torch.tensor(lengths, device=device)[None]
        )
        peak = target.amax(-1)
        # Cut low-confidence teacher frames. Give settled nonblank decisions most of the weight.
        weight = valid * (peak >= 0.80) * (0.035 + 1 - target[:, :, 0])
        nll = -(target[:, :-1] * prediction[:, :-1]).sum(-1)
        paired = (weight[:, :-1] * nll).sum() / weight[:, :-1].sum().clamp_min(1)
        # Time-average of the least blank-like fifth of a known negative. The
        # noisy teacher can hallucinate Morse on real non-CW modulation.
        blank = -prediction[: lengths[-1], -1, 0]
        difficult = blank.topk(max(1, len(blank) // 5)).values.mean()
        return paired + 0.8 * difficult
    finally:
        model.train()
