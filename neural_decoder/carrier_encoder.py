"""Frequency-attentive keying encoder with explicit carrier and mark supervision."""

import torch
from torch import nn
from torch.nn import functional as F


class PerChannelNormalization(nn.Module):
    """Learn per-frequency gain/compression with two causal averaging time scales."""

    def __init__(self):
        super().__init__()
        self.alpha = nn.Parameter(torch.full((112,), 1.7))
        self.root = nn.Parameter(torch.zeros(112))
        self.blend = nn.Parameter(torch.zeros(112))
        self.rank_scale = nn.Parameter(torch.zeros(()))
        self.projection = nn.Linear(112, 48)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, log_power):
        power = log_power.float().clamp(-16, 18).exp().transpose(1, 2)
        smooth = [
            F.avg_pool1d(F.pad(power, (n - 1, 0), mode="replicate"), n, stride=1).transpose(1, 2)
            for n in (16, 64)
        ]
        floor = torch.lerp(smooth[0], smooth[1], self.blend.sigmoid())
        ratio = power.transpose(1, 2) / (1e-5 + floor).pow(self.alpha.sigmoid())
        root = self.root.sigmoid()
        return ((2 + ratio).pow(root) - 2**root).log1p()


class CarrierEncoder(nn.Module):
    """A shared frequency scorer estimates a carrier distribution at every frame.

    Pooling near a carrier produces a pitch-invariant time series. The dilated
    temporal filters model mark/gap timing alongside the full spectral encoder.
    """

    def __init__(self, d_model, pcen=False, timing=False):
        super().__init__()
        self.history = (63 if pcen else 31) + 4 * (1 + 4 + 16)
        self.pcen = PerChannelNormalization() if pcen else None
        self.rank = nn.Sequential(nn.Linear(5, 12), nn.SiLU(), nn.Linear(12, 1))
        self.in_proj = nn.Linear(9, 48)
        self.layers = nn.ModuleList([nn.Conv1d(48, 48, 5, dilation=d) for d in (1, 4, 16)])
        self.norms = nn.ModuleList([nn.LayerNorm(48) for _ in self.layers])
        self.key = nn.Linear(48, 1)
        self.out = nn.Linear(49, d_model)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.timing_windows = (5, 12, 30, 80, 160) if timing else ()
        self.timing = None
        if timing:
            self.history += max(self.timing_windows)
            self.timing = nn.Sequential(nn.Linear(2 * len(self.timing_windows), 40), nn.SiLU(),
                                        nn.Linear(40, d_model))
            nn.init.zeros_(self.timing[-1].weight)
            nn.init.zeros_(self.timing[-1].bias)

    def forward(self, frames, history=None):
        joined = frames if history is None else torch.cat((history, frames), 1)
        long = joined[..., 40:152]
        fast = joined[..., 152:264]
        contrast = long - long.mean(-1, keepdim=True)
        # Only past frames enter the local mean and variance.
        parts = torch.cat((contrast, contrast.square()), -1).transpose(1, 2)
        average, square = F.avg_pool1d(F.pad(parts, (31, 0)), 32, stride=1).transpose(1, 2).chunk(2, -1)
        variation = (square - average.square()).clamp_min(1e-5).sqrt()
        high = fast - fast.mean(-1, keepdim=True)
        stats = torch.stack((contrast, high, average, variation, (long - fast).clamp(-10, 10)), -1)
        logits = average + 0.45 * contrast + self.rank(stats).squeeze(-1)
        normalized = None
        if self.pcen is not None:
            normalized = self.pcen(long)
            logits = logits + self.pcen.rank_scale * normalized
        weights = logits.softmax(-1)

        def pool(x):
            return (weights * x).sum(-1)

        summaries = torch.stack(
            [
                pool(long),
                pool(fast),
                pool(contrast),
                pool(high),
                pool(average),
                pool(variation),
                long.mean(-1),
                fast.mean(-1),
                weights.amax(-1),
            ],
            -1,
        )
        hidden = self.in_proj(summaries)
        if normalized is not None:
            hidden = hidden + self.pcen.projection(normalized)
        for layer, norm in zip(self.layers, self.norms):
            x = norm(hidden).transpose(1, 2)
            hidden = hidden + F.silu(layer(F.pad(x, (4 * layer.dilation[0], 0)))).transpose(1, 2)
        key = self.key(hidden)
        rhythm = None
        if self.timing is not None:
            # Occupancy and transition rate over several past windows distinguish short element
            # gaps from long pauses relative to the current sender's speed.
            prob = key.sigmoid().transpose(1, 2)
            change = F.pad(torch.diff(prob), (1, 0)).abs()
            evidence = torch.cat((prob, change), 1)
            context = [F.avg_pool1d(F.pad(evidence, (n - 1, 0)), n, stride=1)
                       for n in self.timing_windows]
            rhythm = self.timing(torch.cat(context, 1).transpose(1, 2)[:, -frames.size(1):])
        hidden = hidden[:, -frames.size(1) :]
        key = key[:, -frames.size(1) :]
        embedding = self.out(torch.cat((hidden, key.sigmoid()), -1))
        if rhythm is not None:
            embedding = embedding + rhythm
        return embedding, key[..., 0], logits[:, -frames.size(1) :], joined[:, -self.history :].clone()


def supervision(key, pitch, annotations):
    key_ref = torch.zeros_like(key)
    mask = torch.zeros_like(key)
    pitch_ids = []
    for index, (marks, carrier) in enumerate(annotations):
        count = len(marks)
        key_ref[index, :count] = torch.as_tensor(marks, device=key.device)
        mask[index, :count] = 1.0
        pitch_ids.append(carrier)
    freq = torch.arange(10, 122, device=pitch.device) * (8000 / 512)
    centers = torch.tensor(pitch_ids, device=pitch.device)
    target = (-0.5 * ((freq[None, :] - centers[:, None]) / 18.0) ** 2).softmax(-1)
    key_loss = F.binary_cross_entropy_with_logits(key.float(), key_ref.float(), reduction="none")
    carrier_loss = -(pitch.log_softmax(-1, dtype=torch.float32) * target[:, None]).sum(-1)
    on = key_ref * mask
    return (key_loss * mask).sum() / mask.sum().clamp_min(1) + 0.25 * (
        carrier_loss * on
    ).sum() / on.sum().clamp_min(1)
