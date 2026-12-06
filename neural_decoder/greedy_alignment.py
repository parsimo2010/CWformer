"""Train the framewise argmax on a legal alignment of a known training transcript."""

import numpy as np
import torch
import torch.nn.functional as F


def forced_path(scores, tokens):
    """Maximum probability CTC state path, allowing skips only between distinct symbols."""
    states = np.zeros(2 * len(tokens) + 1, dtype=np.int64)
    states[1::2] = tokens
    if not len(scores):
        raise ValueError("Empty acoustic sequence")
    previous = np.full(len(states), -np.inf, dtype=np.float32)
    previous[: min(2, len(states))] = scores[0, states[:2]]
    offsets = np.zeros((len(scores), len(states)), dtype=np.int8)
    skip = (states[2:] != 0) & (states[2:] != states[:-2])
    for t in range(1, len(scores)):
        best = previous.copy()
        move = previous[:-1] > best[1:]
        np.copyto(best[1:], previous[:-1], where=move)
        offsets[t, 1:] = move
        move = skip & (previous[:-2] > best[2:])
        np.copyto(best[2:], previous[:-2], where=move)
        offsets[t, 2:][move] = 2
        previous = best + scores[t, states]
    stop = len(states) - 1
    if stop and previous[-2] > previous[-1]:
        stop -= 1
    if not np.isfinite(previous[stop]):
        raise ValueError("No legal CTC alignment of the training transcript")
    path = np.empty(len(scores), dtype=np.int64)
    for t in range(len(scores) - 1, -1, -1):
        path[t] = states[stop]
        stop -= offsets[t, stop]
    return path


def greedy_margin(log_probs, rows, lengths, margin=0.4):
    values = log_probs.detach().float().cpu().numpy()
    paths = [forced_path(values[:n, b], row[1]) for b, (n, row) in enumerate(zip(lengths, rows))]
    labels = torch.as_tensor(np.concatenate(paths), device=log_probs.device)
    scores = torch.cat([log_probs[:n, b] for b, n in enumerate(lengths)])
    best = scores.topk(2, dim=-1)
    competitor = torch.where(best.indices[:, 0] == labels, best.values[:, 1], best.values[:, 0])
    target = scores.gather(1, labels[:, None]).squeeze(1)
    # Keep easy blanks from swamping rare keyed characters and word spaces.
    weights = torch.where(labels == 0, 0.18, 1.0)
    return (F.relu(competitor - target + margin) * weights).sum() / weights.sum()
