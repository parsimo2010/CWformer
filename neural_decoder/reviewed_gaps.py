"""Training-only internal space odds in partially labelled continuous recordings."""

import torch
from torch.nn import functional as F

from neural_decoder.survey_objectives import alternatives


def possible(y, frames):
    return len(y) + sum(a == b for a, b in zip(y, y[1:])) <= frames


def contrast(log_probs, examples, rng, limit=2):
    """Compare the reference to one-gap edits, marginalizing both outer edges."""
    owners, targets, lengths, sizes, groups = [], [], [], [], []
    segments, correct, wrong = [], [], []
    for i, (_, tokens, (left, right), _) in enumerate(examples):
        n = right - left
        if not 0 <= left <= right <= log_probs.shape[0] or not possible(tokens, n):
            raise ValueError("Invalid reviewed interval or transcript")
        rivals = [
            y[1:-1] for y in alternatives((1, *tokens, 1), limit, rng) if possible(y[1:-1], n)
        ]
        if not rivals:
            continue
        ref = len(groups)
        for spelling in [tokens, *rivals]:
            start = len(owners)
            for y in (spelling, (1, *spelling), (*spelling, 1), (1, *spelling, 1)):
                if possible(y, n):
                    owners.append(len(segments))
                    targets.extend(y)
                    lengths.append(n)
                    sizes.append(len(y))
            groups.append(slice(start, len(owners)))
        segments.append(log_probs[left:right, i])
        correct.extend([ref] * len(rivals))
        wrong.extend(range(ref + 1, len(groups)))
    if not wrong:
        return log_probs.new_zeros(())
    scores = torch.nn.utils.rnn.pad_sequence(segments)
    losses = F.ctc_loss(
        scores[:, owners].float(),
        torch.tensor(targets, device=scores.device, dtype=torch.long),
        lengths,
        sizes,
        reduction="none",
    )
    likelihood = torch.stack([torch.logsumexp(-losses[g], dim=0) for g in groups])
    return F.softplus(0.5 * (likelihood[wrong] - likelihood[correct])).mean()
