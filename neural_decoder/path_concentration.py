"""CTC training with a penalty on uncertainty between valid emission times."""

import torch
import torch.nn.functional as F

from neural_decoder.continuous_training import partial_ctc


def path_cost(log_probs, scale, *, examples=(), target=None, lengths=None, counts=None):
    """Return -log(sum over reference paths of p(path)**scale) / scale per token.

    CTC assumes normalised log probabilities, including in its backward formula.
    Normalise each frame after scaling and correct the exact partition function
    on the valid time samples only. The same correction applies to all allowed
    spellings of a transcript including the optional spaces around a partial crop.
    """
    if not 1.0 <= scale <= 4.0:
        raise ValueError("Path exponent outside [1, 4]")
    lp = log_probs.float() * scale
    q = lp.log_softmax(-1)
    z = lp.logsumexp(-1)
    if examples:
        if len(examples) != z.size(1):
            raise ValueError("Expected one partial target per stream")
        ll = partial_ctc(q, examples)
        norm = max(1, sum(len(row[1]) for row in examples))
        correction = torch.stack(
            [z[a:b, i].sum() for i, (_, _, (a, b), _) in enumerate(examples)]
        ).sum()
    else:
        norm = max(1, sum(counts))
        ll = F.ctc_loss(q, target, lengths, counts, reduction="sum") / norm
        valid = torch.arange(z.size(0), device=z.device)[:, None] < torch.as_tensor(
            lengths, device=z.device
        )
        correction = z.masked_fill(~valid, 0.0).sum()
    return (ll - correction / norm) / scale
