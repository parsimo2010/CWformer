"""Minimum expected character error over a small acoustic CTC hypothesis list."""

import numpy as np
import torch
from torch.nn import functional as F

from neural_decoder.field_data import decode_token


def _tokens(path):
    transitions = np.r_[True, path[1:] != path[:-1]]
    ids = path[transitions & (path != 0)].tolist()
    while ids and ids[0] == 1:
        ids.pop(0)
    while ids and ids[-1] == 1:
        ids.pop()
    return (1, *ids, 1) if ids else ()


def expected_cer(log_probs, rows, lengths, rng):
    from neural_decoder.train_field import distance, normalize

    scores = log_probs.detach().cpu().numpy()
    owner, candidates, costs, counts = [], [], [], []
    for i, ((_, reference, _), n) in enumerate(zip(rows, lengths)):
        x = scores[:n, i]
        best = x.argmax(-1)
        choices = {tuple(reference), _tokens(best)}
        # Alternate one near-tied decision and sample CTC paths at two temperatures.
        top = np.argpartition(x, -2, axis=-1)[:, -2:]
        alt = np.where(top[:, 0] == best, top[:, 1], top[:, 0])
        frames = np.arange(n)
        margin = x[frames, best] - x[frames, alt]
        for j in np.argsort(margin)[:3]:
            path = best.copy()
            path[j] = alt[j]
            choices.add(_tokens(path))
        for temperature in (0.85, 1.2):
            choices.add(_tokens((x + temperature * rng.gumbel(size=x.shape)).argmax(-1)))
        ref = normalize("".join(decode_token(t) for t in reference))
        before = len(candidates)
        for y in sorted(choices):
            if len(y) + sum(a == b for a, b in zip(y, y[1:])) <= n:
                hyp = normalize("".join(decode_token(t) for t in y))
                owner.append(i)
                candidates.append(y)
                costs.append(distance(hyp, ref) / max(1, len(ref)))
        counts.append(len(candidates) - before)
    likelihood = -F.ctc_loss(
        log_probs[:, owner],
        torch.tensor([t for y in candidates for t in y], device=log_probs.device, dtype=torch.long),
        [lengths[i] for i in owner],
        [len(y) for y in candidates],
        reduction="none",
    )
    risks = likelihood.new_tensor(costs)
    distributions = likelihood.split(counts)
    return torch.stack(
        [((lp / 1.5).softmax(0) * risk).sum() for lp, risk in zip(distributions, risks.split(counts))]
    ).mean()
