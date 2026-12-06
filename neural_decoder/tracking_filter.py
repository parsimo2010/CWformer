"""Causal second audio view focused on the acquired keyed carrier."""

import numpy as np
from scipy.signal import butter, sosfilt


class TrackingFilter:
    """Acquire on modulation, then carry oscillator and filter state across blocks."""

    def __init__(self, rate):
        self.rate = rate
        self.n = round(0.032 * rate)
        self.window = np.hanning(self.n)
        self.freq = np.fft.rfftfreq(self.n, 1 / rate)
        self.search = np.flatnonzero((self.freq >= 250) & (self.freq <= 1450))
        self.history = np.zeros(self.n)
        self.mean = np.zeros(len(self.search))
        self.square = np.zeros_like(self.mean)
        self.pitch = None
        self.phase = 0.0
        self.sos = butter(3, 65, fs=rate, output="sos")
        self.zi = np.zeros((len(self.sos), 2), np.complex128)

    def block(self, x):
        # Update the oscillator using only earlier blocks. Analyze the new samples
        # afterwards on a 16 ms auxiliary grid, independent of neural feature hops.
        y = x.copy()
        if self.pitch is not None:
            step = 2 * np.pi * self.pitch / self.rate
            osc = np.exp(1j * (self.phase + step * np.arange(len(x))))
            self.phase = (self.phase + step * len(x)) % (2 * np.pi)
            z, self.zi = sosfilt(self.sos, x * osc.conj(), zi=self.zi)
            y = (0.18 * x + 1.64 * (z * osc).real).astype(np.float32)
        joined = np.concatenate((self.history, x))
        frames = np.lib.stride_tricks.sliding_window_view(joined, self.n)[self.n // 2 :: self.n // 2]
        for frame in frames:
            power = np.abs(np.fft.rfft(self.window * frame)[self.search])
            self.mean += 0.045 * (power - self.mean)
            self.square += 0.045 * (power**2 - self.square)
        self.history = joined[-self.n :]
        variance = np.maximum(0.0, self.square - self.mean**2)
        if self.pitch is not None:
            variance *= 1 + 0.8 * np.exp(-(((self.freq[self.search] - self.pitch) / 55) ** 2))
        peak = np.argmax(variance)
        if variance[peak] > 6 * np.median(variance) + 1e-12:
            self.pitch = self.freq[self.search[peak]]
        return y


def focused_audio(x, rate):
    tracker = TrackingFilter(rate)
    n = round(0.12 * rate)
    return np.concatenate([tracker.block(x[i : i + n]) for i in range(0, len(x), n)])


def combine(raw, focused, weight):
    from scipy.special import logsumexp

    values = (1 - weight) * raw + weight * focused
    return values - logsumexp(values, axis=-1, keepdims=True)


class OnlineViews:
    """Synchronize evidence from both frontend streams on the native 120 ms grid."""

    def __init__(self, model, mix, beam=1, seeded_crop=False, observe=None):
        from neural_decoder.listen_field import OnlineCW, GreedyCTC, PrefixCTC

        self.mix = mix
        self.observe = observe
        self.frames = [[], []]
        self.paths = [
            OnlineCW(model, 120, seeded_crop=seeded_crop, observe=scores.append) for scores in self.frames
        ]
        self.n = self.paths[0].n
        self.cfg = model.config.mel
        self.tracker = TrackingFilter(self.cfg.sample_rate)
        self.pending = np.empty(0, np.float32)
        dt = 2000 * self.cfg.hop_length / self.cfg.sample_rate
        self.decoder = GreedyCTC() if beam == 1 else PrefixCTC(beam, max(1, round(330 / dt)))
        self.leading = True
        self.finished = False

    def _consume(self):
        from neural_decoder.field_data import decode_token

        if not self.frames[0]:
            return ""
        raw, focused = (np.concatenate(buf) for buf in self.frames)
        for buf in self.frames:
            buf.clear()
        values = combine(raw, focused, self.mix)
        if self.observe:
            self.observe(values)
        text = "".join(decode_token(t) for t in self.decoder.feed(values))
        if self.leading:
            text = text.lstrip()
            self.leading = not bool(text)
        return text

    def _block(self, x):
        self.paths[0].feed(x)
        self.paths[1].feed(self.tracker.block(x))
        return self._consume()

    def feed(self, audio):
        if self.finished:
            raise RuntimeError("Decoder already flushed")
        joined = np.concatenate((self.pending, audio))
        upto = len(joined) // self.n * self.n
        out = [self._block(joined[i : i + self.n]) for i in range(0, upto, self.n)]
        self.pending = joined[upto:].copy()
        return "".join(out)

    def flush(self):
        from neural_decoder.field_data import decode_token

        if self.finished:
            return ""
        self.finished = True
        text = self._block(self.pending) if len(self.pending) else ""
        for path in self.paths:
            path.flush()
        return text + self._consume() + "".join(decode_token(t) for t in self.decoder.flush())
