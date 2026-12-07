"""Coherent two-aperture phase cues within the existing 64 ms receiver window."""

import math

import torch
from torch import nn

WIDE_FEATURES = 3 * 264
PHASE_FEATURES = WIDE_FEATURES + 3 * 112 * 4


class PhasePowers(nn.Module):
    """Four interference powers yield normalized real and imaginary cross-spectra."""

    def __init__(self):
        super().__init__()
        bins = torch.cat([torch.arange(10, 122) + i * 64 for i in range(3)])
        angle = -2 * math.pi * (bins * 192 % 512).float() / 512
        self.register_buffer("bins", bins, persistent=False)
        self.register_buffer(
            "phase_rotation",
            torch.polar(torch.ones_like(angle), angle),
            persistent=False,
        )
        self.register_buffer("window", torch.hann_window(160), persistent=False)

    def forward(self, frames, center):
        # 160-sample windows centered 192 samples apart, with a 32-sample gap.
        left = torch.fft.rfft(
            frames[..., center - 176 : center - 16] * self.window, n=512
        ).index_select(-1, self.bins)
        right = torch.fft.rfft(
            frames[..., center + 16 : center + 176] * self.window, n=512
        ).index_select(-1, self.bins)
        right = right * self.phase_rotation
        cross = 2 * left.conj() * right
        total = left.abs().square() + right.abs().square()
        powers = torch.stack(
            [
                total + cross.real,
                total - cross.real,
                total + cross.imag,
                total - cross.imag,
            ],
            dim=-1,
        )
        return powers.clamp_min(0).flatten(-2)


class PhaseCorrection(nn.Module):
    """Frequency-shared bounded correction of each receiver's long/short spectral evidence."""

    def __init__(self):
        super().__init__()
        self.correction = nn.Sequential(nn.Linear(5, 12), nn.SiLU(), nn.Linear(12, 2))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self, features):
        base = features[..., :WIDE_FEATURES].reshape(*features.shape[:-1], 3, 264)
        plus_i, minus_i, plus_q, minus_q = (
            features[..., WIDE_FEATURES:]
            .reshape(*features.shape[:-1], 3, 112, 4)
            .unbind(-1)
        )
        real = ((plus_i - minus_i) * 0.5).tanh()
        imag = ((plus_q - minus_q) * 0.5).tanh()
        long = base[..., 40:152]
        fast = base[..., 152:]
        stats = torch.stack(
            [
                real,
                imag,
                real.square() + imag.square(),
                (long - long.mean(-1, keepdim=True)) * 0.25,
                (fast - fast.mean(-1, keepdim=True)) * 0.25,
            ],
            dim=-1,
        )
        delta = 2.5 * (self.correction(stats) / 2.5).tanh()
        return torch.cat(
            [base[..., :40], long + delta[..., 0], fast + delta[..., 1]], dim=-1
        ).flatten(-2)
