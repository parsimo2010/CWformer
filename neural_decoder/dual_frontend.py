"""Native 8 kHz features for simultaneous key-edge and adjacent-carrier evidence."""

import torch
from torch import nn
from torch.nn import functional as F

from neural_decoder.mel_frontend import _create_mel_filterbank


class DualFrontend(nn.Module):
    """A centered 25 ms mel aperture and 64 ms linear spectrum on one grid."""

    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.register_buffer("short_window", 2 * torch.hann_window(200), persistent=False)
        self.register_buffer("long_window", torch.hann_window(512), persistent=False)
        self.register_buffer("fast_window", torch.hann_window(112), persistent=False)
        basis = _create_mel_filterbank(200, 8000, 40, 200, 1400)
        self.register_buffer("basis", basis, persistent=False)

    def _features(self, frames):
        # Double the short-window amplitude to match the 16 kHz DFT scale.
        center = self.config.n_fft // 2
        short_frames = frames[..., center - 100 : center + 100]
        short = torch.fft.rfft(short_frames * self.short_window)
        mel = short.abs().square() @ self.basis.T
        long = torch.fft.rfft(frames[..., center - 256 : center + 256] * self.long_window)
        spectrum = long[..., 10:122].abs().square()
        bands = [mel, spectrum]
        if self.config.n_mels >= 264:
            fast = torch.fft.rfft(frames[..., center - 56 : center + 56] * self.fast_window, n=512)
            bands.append(fast[..., 10:122].abs().square())
        if self.config.n_mels == 344:
            for offset in (320, 640):
                aperture = frames[..., center + offset - 100 : center + offset + 100]
                future = torch.fft.rfft(aperture * self.short_window)
                bands.append(future.abs().square() @ self.basis.T)
        return (torch.cat(bands, dim=-1) + 1e-6).log()

    def compute_streaming(self, audio, stft_buffer=None):
        cfg = self.config
        audio = (
            F.pad(audio, (cfg.n_fft // 2, 0))
            if stft_buffer is None
            else torch.cat((stft_buffer, audio), dim=-1)
        )
        if audio.shape[-1] < cfg.n_fft:
            return audio.new_empty((len(audio), 0, cfg.n_mels)), audio
        frames = audio.unfold(-1, cfg.n_fft, cfg.hop_length)
        return self._features(frames), audio[:, frames.size(1) * cfg.hop_length :].clone()

    def forward(self, audio, audio_lengths=None):
        features, _ = self.compute_streaming(F.pad(audio, (0, self.config.n_fft // 2)))
        lengths = None if audio_lengths is None else audio_lengths // self.config.hop_length + 1
        return features, lengths


class SpectralResidual(nn.Module):
    """Learn a correction to the pretrained 40-channel representation."""

    def __init__(self):
        super().__init__()
        self.projection = nn.Sequential(nn.LayerNorm(112), nn.Linear(112, 96), nn.SiLU(), nn.Linear(96, 40))
        nn.init.zeros_(self.projection[-1].weight)
        nn.init.zeros_(self.projection[-1].bias)

    def forward(self, features):
        return features[..., :40] + self.projection(features[..., 40:152])


class LookaheadAttention(nn.Module):
    """Attend to the current, +40 ms, and +80 ms short-aperture observations."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(40)
        self.query = nn.Linear(40, 32)
        self.key = nn.Linear(40, 32)
        self.value = nn.Linear(40, 40)
        self.offset_bias = nn.Parameter(torch.zeros(3))
        nn.init.zeros_(self.value.weight)
        nn.init.zeros_(self.value.bias)

    def forward(self, mel):
        views = torch.stack((mel[..., :40], mel[..., 264:304], mel[..., 304:344]), dim=-2)
        x = self.norm(views)
        query = self.query(x[..., :1, :])
        weights = ((query * self.key(x)).sum(-1) / (32**0.5) + self.offset_bias).softmax(-1)
        return (weights[..., None] * self.value(x)).sum(-2)
