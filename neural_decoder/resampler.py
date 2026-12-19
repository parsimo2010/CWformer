"""Rate conversion shared by the training and ONNX receivers."""

import math

import numpy as np
from scipy.signal import firwin


class StreamingResampler:
    """Stateful zero-centered Kaiser polyphase resampling with bounded history.

    Output matches resample_poly's default window and zero boundary padding.
    Non-final writes wait for the last input tap (about 1 ms at CW rates).
    """

    def __init__(self, rate, target_rate):
        divisor = math.gcd(rate, target_rate)
        self.up, self.down = target_rate // divisor, rate // divisor
        m = max(self.up, self.down)
        self.half = 10 * m
        self.kernel = ((self.up * firwin(2 * self.half + 1, 1 / m, window=("kaiser", 5))).astype(np.float32)
                       if m > 1 else None)
        self.origin, self.count, self.emitted = 0, 0, 0
        self.buf = np.empty(0, dtype=np.float32)
        self.finished = False

    def feed(self, audio, *, final=False):
        if self.finished:
            raise RuntimeError("Audio resampler already finalized")
        self.finished = final
        audio = np.asarray(audio, dtype=np.float32)
        if self.kernel is None:
            return audio
        self.buf = np.concatenate((self.buf, audio))
        self.count += len(audio)
        stop = (self.count * self.up + (self.down - 1 if final else self.down - 1 - self.half)) // self.down
        q = np.arange(self.emitted, stop, dtype=np.int64) * self.down
        if not len(q):
            return np.empty(0, dtype=np.float32)
        # Centered Kaiser real taps. Each row uses input indices spanning one polyphase branch.
        lo = (q - self.half + self.up - 1) // self.up
        src = lo[:, None] + np.arange(2 * self.half // self.up + 1)
        i = self.half + q[:, None] - src * self.up
        invalid = (src < 0) | (src >= self.count) | (i < 0) | (i > 2 * self.half)
        taps = self.kernel[np.clip(i, 0, 2 * self.half)]
        samples = self.buf[np.clip(src - self.origin, 0, len(self.buf) - 1)]
        result = np.sum(np.where(invalid, 0, samples * taps), axis=1, dtype=np.float32)
        self.emitted = stop
        last = max(self.origin, min(self.count, (stop * self.down - self.half + self.up - 1) // self.up))
        self.buf = self.buf[last - self.origin:].copy()
        self.origin = last
        return result
