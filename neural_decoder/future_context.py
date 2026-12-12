"""One bounded attention operation over encoded future acoustic frames."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class FutureContext(nn.Module):
    def __init__(self, width, frames):
        super().__init__()
        self.frames = frames
        self.heads = 4
        self.depth = 16
        size = self.heads * self.depth
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * size)
        self.bias = nn.Parameter(torch.zeros(self.heads, frames + 1))
        self.output = nn.Linear(size, width)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, encoded, lengths=None, *, finish=True):
        """Emit only frames with sufficient future audio, masking missing keys at EOF."""
        batch, steps, width = encoded.shape
        count = steps if finish else max(0, steps - self.frames)
        if not count:
            return encoded[:, :0]
        q, k, v = (
            self.qkv(self.norm(encoded))
            .reshape(batch, steps, 3, self.heads, self.depth)
            .unbind(2)
        )
        horizon = self.frames + 1
        if finish:
            k = F.pad(k, (0, 0, 0, 0, 0, self.frames))
            v = F.pad(v, (0, 0, 0, 0, 0, self.frames))
        keys = k.unfold(1, horizon, 1)
        logits = (q[:, :count, :, :, None] * keys).sum(-2) / math.sqrt(self.depth)
        logits = logits.float() + self.bias
        if finish:
            positions = torch.arange(count, device=q.device)[:, None] + torch.arange(
                horizon, device=q.device
            )
            if lengths is None:
                lengths = torch.full((batch,), steps, device=q.device)
            # A padding query must remain numerically defined. Its own output is discarded.
            available = (positions[None] < lengths.to(q.device)[:, None, None]) | (
                positions == positions[:, :1]
            )
            logits = logits.masked_fill(~available[:, :, None], -torch.inf)
        weights = logits.softmax(-1).to(v.dtype)
        pooled = (v.unfold(1, horizon, 1) * weights.unsqueeze(-2)).sum(-1).flatten(2)
        return encoded[:, :count] + self.output(pooled)

    def stream(self, encoded, pending):
        frames = encoded if pending is None else torch.cat((pending, encoded), 1)
        return self(frames, finish=False), frames[:, -self.frames :].clone()
