"""Past-only receiver gain experiment for weak absolute levels at constant SNR."""

import math

import torch
from torch.nn import functional as F

from neural_decoder.dual_frontend import ReceiverBandAttention


class LevelControlledReceiver(ReceiverBandAttention):
    """Use the same gain across receiver bands, preserving contrast and quiet.

    A 512-point Hann aperture has coherent gain 256, so a sinusoid of peak
    amplitude 0.18 gives a log peak power near 6.27. Raise quiet input toward
    that calibration using only the current frame and the preceding 63 frames.
    The original receiver's band attention and learned parameters are unchanged.
    """

    memory = 63
    reference = 6.25
    maximum = 42 * math.log(10) / 10
    floor = math.log(1e-6)

    def control(self, frames, previous=None):
        x = frames.float()
        view = x.reshape(*x.shape[:-1], 3, 264)
        peak = view[..., 40:152].amax((-1, -2))
        history = (
            F.pad(peak, (self.memory, 0), value=self.floor)
            if previous is None
            else torch.cat((previous, peak), 1)
        )
        envelope = F.max_pool1d(history[:, None], self.memory + 1, stride=1)[:, 0]
        gain = (self.reference - envelope).clamp(min=0, max=self.maximum)
        # Scale the measured power before adding the known numerical floor.
        # All-zero frames must stay silent even when gain rises between calls.
        power = torch.expm1((x - self.floor).clamp(min=0))
        scaled = torch.log1p(power * gain.exp().unsqueeze(-1)) + self.floor
        corrected = torch.where(gain.unsqueeze(-1) > 0, scaled, x)
        return corrected, history[:, -self.memory :].clone()

    def forward(self, frames, past=None):
        levels, bands = past if past is not None else (None, None)
        normalized, latest = self.control(frames, levels)
        result, state = super().forward(normalized, bands)
        return result, (latest, state)
