"""One bounded convolution on the observed spectrum for a greedy receiver."""

import torch
from torch import nn
from torch.nn import functional as F

# Both models have the same temporal span, parameter count and arithmetic.
OFFSETS = {"receiver-history": 0, "receiver-aperture": 16}


class MarkContext(nn.Module):
    """Residual on 40 input mel channels from the 14, 25 and 64 ms spectra.

    Hold a fixed number of 10 ms observations before sending a frame to the
    original causal acoustic stack. The delayed input and the past projected
    frames are the entire stream state.
    """

    width = 160
    span = 32

    def __init__(self, right):
        super().__init__()
        if right not in (0, 16):
            raise ValueError("Expected zero or 16 additional 10 ms frames")
        self.left = self.span - right
        self.right = right
        self.project = nn.Sequential(nn.LayerNorm(264), nn.Linear(264, self.width), nn.SiLU())
        self.filter = nn.Conv1d(self.width, self.width, self.span + 1, groups=20)
        self.readout = nn.Sequential(
            nn.LayerNorm(self.width), nn.SiLU(), nn.Linear(self.width, 40)
        )
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def enhance(self, x, projected):
        h = self.filter(projected.transpose(1, 2)).transpose(1, 2)
        return torch.cat((x[..., :40] + self.readout(h), x[..., 40:]), -1)

    def forward(self, x, lengths=None):
        hidden = self.project(x)
        if lengths is not None:
            valid = (
                torch.arange(x.shape[1], device=x.device)[None, :] < lengths.to(x.device)[:, None]
            )
            hidden = hidden.masked_fill(~valid[..., None], 0)
        return self.enhance(x, F.pad(hidden, (0, 0, self.left, self.right)))

    def stream(self, x, state=None, *, finish=False):
        """Never emit a frame twice. At EOF use the same zeros as batched training."""
        if state is None:
            h = F.pad(self.project(x), (0, 0, self.left, 0))
        else:
            past, pending = state
            h = torch.cat((past, self.project(x)), 1) if x.size(1) else past
            x = torch.cat((pending, x), 1)
        if finish:
            return (self.enhance(x, F.pad(h, (0, 0, 0, self.right))) if x.size(1) else x), None
        n = max(0, x.size(1) - self.right)
        memory = h[:, n:].clone(), x[:, n:].clone()
        return (self.enhance(x[:, :n], h) if n else x[:, :0]), memory


def parameters(model, scale):
    """Give a new projection a larger step than the pretrained acoustic layers."""
    if model.mark_context is None or not 0 < scale <= 100:
        raise ValueError("Invalid context group")
    branch = list(model.mark_context.parameters())
    ids = {id(p) for p in branch}
    other = [p for p in model.parameters() if id(p) not in ids]
    return [dict(params=other, lr_scale=1.0), dict(params=branch, lr_scale=scale)]
