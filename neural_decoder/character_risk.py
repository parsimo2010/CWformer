"""Training-only objectives for acoustically ambiguous spaces and displayed character edits."""

import itertools

import numpy as np
import torch
import torch.nn.functional as F

from neural_decoder.continuous_training import RATE, audio
from neural_decoder.field_data import decode_token
from neural_decoder.train_field import distance, normalize


def cold_example(part, front, signal=None):
    x = audio(part.path) if signal is None else signal
    wave = x[part.start : part.stop]
    features = front(wave if wave.flags.writeable else wave.copy(), RATE, field=True)
    return features, part.tokens, (0, (len(features) + 1) // 2), []


def gap_variants(tokens, optional):
    """Allow an ordinary space before each specified keyed symbol, indexed from zero."""
    choices = [()]
    keyed = 0
    space = False
    for token in tokens:
        if token == 1:
            space = True
            continue
        if keyed in optional:
            choices = [
                (*prefix, *gap, token) for prefix in choices for gap in ((), (1,))
            ]
        else:
            gap = (1,) if space else ()
            choices = [(*prefix, *gap, token) for prefix in choices]
        space = False
        keyed += 1
    return choices


def optional_indices(part, ledger, rng):
    ends = [e for e, _ in part.ends]
    available = [
        i
        for i in range(1, len(ends))
        if (part.path.stem, ends[i - 1], ends[i]) in ledger
    ]
    if len(available) > 2:
        return sorted(rng.choice(available, 2, replace=False).tolist())
    return available


def display(ids):
    return normalize("".join(decode_token(i) for i in ids))


def string_risk(log_probs, lengths, targets, rng):
    """CTC sequence posterior expectation on the reference and acoustically drawn hypotheses."""
    # A NumPy draw with an update-derived seed gives reproducible candidate paths
    # across restarts and leaves the acoustic network's dropout RNG untouched.
    with torch.no_grad():
        p = (log_probs.detach().float() / 1.3).softmax(-1).cpu().numpy()
        cumulative = p.cumsum(-1)
        cumulative[:, :, -1] = 1.0
    owners, labels, costs, input_lengths, target_lengths = [], [], [], [], []
    groups = []
    for i, (frames, reference) in enumerate(zip(lengths, targets, strict=True)):
        ref = tuple(reference)
        candidates = {ref}
        greedy_path = p[:frames, i].argmax(-1)
        candidates.add(
            tuple(k for k, _ in itertools.groupby(greedy_path.tolist()) if k)
        )
        # Invert six independent uniforms per frame. Do not draw from padded frames.
        draws = rng.random((frames, 6, 1), dtype=np.float32)
        paths = (draws > cumulative[:frames, i, None, :]).sum(-1)
        for path in paths.T:
            candidates.add(tuple(k for k, _ in itertools.groupby(path.tolist()) if k))
        start, printed = len(owners), display(ref)
        for y in sorted(candidates):
            owners.append(i)
            labels.extend(y)
            input_lengths.append(frames)
            target_lengths.append(len(y))
            costs.append(distance(printed, display(y)) / max(1, len(printed)))
        groups.append(slice(start, len(owners)))
    y = torch.tensor(labels, dtype=torch.long, device=log_probs.device)
    nll = F.ctc_loss(
        log_probs[:, owners].float(), y, input_lengths, target_lengths, reduction="none"
    )
    edits = torch.tensor(costs, device=log_probs.device)
    return torch.stack(
        [((-nll[g] / 2).softmax(0) * edits[g]).sum() for g in groups]
    ).mean()
