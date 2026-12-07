"""Native 8 kHz features for simultaneous key-edge and adjacent-carrier evidence."""

import torch
from torch import nn
from torch.nn import functional as F

from neural_decoder.mel_frontend import _create_mel_filterbank
from neural_decoder.phase_evidence import PHASE_FEATURES, WIDE_FEATURES, PhasePowers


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
        self.phase_powers = PhasePowers() if cfg.n_mels == PHASE_FEATURES else None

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
            if self.config.n_mels in (WIDE_FEATURES, PHASE_FEATURES):
                # One FFT at each aperture. Integer 1 kHz shifts on both FFT grids
                # represent the original receiver bands at 0, +1 and +2 kHz.
                short_power = short.abs().square()
                for shift in (1, 2):
                    start = 25 * shift
                    bands.append(short_power[..., start:] @ self.basis[:, :-start].T)
                    bins = slice(10 + 64 * shift, 122 + 64 * shift)
                    bands.extend((long[..., bins].abs().square(), fast[..., bins].abs().square()))
                if self.phase_powers is not None:
                    bands.append(self.phase_powers(frames, center))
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


class ReceiverBandAttention(nn.Module):
    """Select a receiver band from present and past spectra before the acoustic encoder."""

    history = 23

    def __init__(self):
        super().__init__()
        self.correction = nn.Sequential(nn.Linear(5, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)
        self.bias = nn.Parameter(torch.tensor([0.0, -2.3, -2.3]))

    def forward(self, frames, past=None):
        views = frames.float().reshape(*frames.shape[:-1], 3, 264)
        long = views[..., 40:152]
        # Restrict crest measurements to the portion supported by the 200–1400 Hz mel bank.
        key_band = long[..., 9:79]
        peak = key_band.amax(-1)
        contrast = peak - long.mean(-1)
        fast = views[..., 152:264]
        fast_peak = fast[..., 9:79].amax(-1)
        sharpness = peak - torch.logsumexp(key_band, -1)
        stats = torch.stack((peak, contrast, fast_peak, fast_peak - fast.mean(-1), sharpness), -1)
        strength = contrast + 0.35 * peak + 0.5 * sharpness + self.correction(stats).squeeze(-1)
        history = (
            F.pad(strength.transpose(1, 2), (self.history, 0), mode="replicate").transpose(1, 2)
            if past is None
            else torch.cat((past, strength), 1)
        )
        average = F.avg_pool1d(history.transpose(1, 2), self.history + 1, stride=1).transpose(1, 2)
        weights = (0.70 * average + 0.30 * strength + self.bias).log_softmax(-1)
        combined = torch.logsumexp(views + weights.unsqueeze(-1), dim=-2)
        return combined, history[:, -self.history :].clone()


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
