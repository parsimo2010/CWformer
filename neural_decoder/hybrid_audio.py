"""Seeded waveform-domain mixtures of labeled training captures and generated CW."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import butter, hilbert, sosfilt, sosfiltfilt, welch
import soundfile as sf

from config import create_default_config
from morse_generator import generate_sample
from neural_decoder.field_data import encode_reference, read_clip, resample


def change_tempo(audio, speed, rate):
    """WSOLA with a locally phase-matched 12 ms crossfade and exact output duration."""
    hop = round(0.012 * rate)
    search = round(0.004 * rate)
    length = round(len(audio) / speed)
    source = np.pad(audio, (0, 4 * hop))
    out = np.zeros(length + 2 * hop, np.float32)
    out[: 2 * hop] = source[: 2 * hop]
    blend = np.linspace(0, 1, hop, dtype=np.float32)
    for pos in range(hop, length, hop):
        center = round(pos * speed)
        lo = max(0, center - search)
        candidates = source[lo : center + search + hop]
        prior = out[pos : pos + hop]
        corr = np.correlate(candidates, prior)
        energy = np.convolve(candidates * candidates, np.ones(hop, np.float32), "valid")
        offset = lo + np.argmax(corr / np.sqrt(energy + 1e-12))
        block = source[offset : offset + 2 * hop]
        prior += blend * (block[:hop] - prior)
        out[pos + hop : pos + 2 * hop] = block[hop:]
    return out[:length]


def carrier(audio, rate):
    f, power = welch(audio, fs=rate, nperseg=min(len(audio), 512))
    keep = (f >= 160) & (f <= 1800)
    return f[keep][np.argmax(power[keep])]


def keying_tempo(audio, speed, rate):
    """Stretch a narrowband keying envelope and keep the carrier at its measured frequency."""
    if not len(audio) or speed == 1:
        return audio.copy()
    if len(audio) < 48:
        return np.interp(
            np.arange(round(len(audio) / speed)) * speed, np.arange(len(audio)), audio
        ).astype(np.float32)
    freq, power = welch(audio, fs=rate, nperseg=min(2048, len(audio)), nfft=8192)
    allowed = np.flatnonzero((freq >= 156) & (freq < min(3891, rate / 2)))
    k = allowed[power[allowed].argmax()]
    local = (abs(freq - freq[k]) <= 150) & (abs(freq - freq[k]) > 15)
    has_tone = power[k] > max(1e-14, 16 * np.median(power[local]))
    residual = audio
    if has_tone:
        # Interpolate the actual carrier peak before demodulating. Stretching a
        # nominal-tuning error would also translate the reconstructed pitch.
        a, b, c = np.log(np.maximum(power[k - 1 : k + 2], 1e-24))
        curvature = a - 2 * b + c
        shift = np.clip((a - c) / (2 * curvature), -0.5, 0.5) if curvature < 0 else 0
        omega = 2 * np.pi * (freq[k] + shift * (freq[1] - freq[0])) / rate
        phase = np.exp(1j * omega * np.arange(len(audio)))
        envelope = sosfiltfilt(
            butter(4, 110, fs=rate, btype="lowpass", output="sos"),
            hilbert(audio) * phase.conj(),
        )
        residual = (audio - (envelope * phase).real).astype(np.float32)
    stretched = change_tempo(residual, speed, rate)
    energy = float(np.mean(stretched * stretched))
    if energy > 1e-16:
        stretched *= np.sqrt(np.mean(residual * residual) / energy)
    if has_tone:
        t = np.arange(len(stretched))
        env = np.interp(t * speed, np.arange(len(envelope)), envelope)
        stretched += (env * np.exp(1j * omega * t)).real.astype(np.float32)
    return stretched


def mix(target, other, db, rng):
    """Set active overlap RMS ratio. Leave the original target length intact."""
    count = min(len(target), len(other))
    start = int(rng.integers(len(target) - count + 1))
    j = int(rng.integers(len(other) - count + 1))
    interference = other[j : j + count]
    rms = lambda a: np.sqrt(np.mean(a * a) + 1e-12)
    result = target.copy()
    result[start : start + count] += interference * (rms(target) / rms(interference) * 10 ** (-db / 20))
    return result


class HybridAudio:
    def __init__(self, root, clips, noise_dir, extended=False, preserve_keying=False, donors=None):
        self.donors = donors
        self.tempo = keying_tempo if preserve_keying else change_tempo
        self.root = root
        self.extended = extended
        self.marks = {}
        self.clips = [c for c in clips if c.split == "train" and c.frames / c.rate <= 12]
        self.seconds = np.array([c.frames / c.rate for c in self.clips])
        self.speeds = np.array([c.wpm or np.nan for c in self.clips])
        self.captures = np.array([c.capture for c in self.clips])
        self.hashes = np.array([c.sha for c in self.clips])
        self.starts = np.array([c.render_start_seconds + c.start / c.rate for c in self.clips])
        self.noise = []
        for path in sorted(Path(noise_dir).glob("noise_*.wav")):
            audio, rate = sf.read(path, dtype="float32", always_2d=True)
            self.noise.append(resample(audio[:, 0], rate, 8000))
        if not self.noise or not self.clips:
            raise ValueError("Waveform mixtures require training clips and recorded receiver noise")

    @lru_cache(maxsize=512)
    def audio(self, index):
        c = self.clips[index]
        x = self.donors.read(c) if self.donors is not None else read_clip(self.root, c)
        return resample(x, c.rate, 8000)

    def real(self, rng, limit, exclude=None):
        eligible = self.seconds <= limit
        if exclude is not None:
            eligible &= self.hashes != exclude
        index = int(rng.choice(np.flatnonzero(eligible)))
        return self.audio(index), self.clips[index].text

    def example(self, seed, front, duration, stress=False, return_clean=False, balance_tempo=False):
        rng = np.random.default_rng(seed)
        # Leave space for the same acquisition and emission margins as field crops.
        limit = duration - 0.49
        mode = int(rng.integers((11 if self.marks else 9) if stress else 6))
        speed = rng.uniform(0.76, 1.32) if mode == 0 or rng.random() < 0.35 else 1
        budget = min(limit * speed, limit / 2 if mode == 1 else limit)
        index = int(rng.choice(np.flatnonzero(self.seconds <= budget)))
        matched_speed = False
        if balance_tempo and rng.random() < 0.72:
            desired = np.exp(rng.uniform(np.log(8), np.log(55)))
            ratios = desired / self.speeds
            # Choose a complete utterance which fits at the requested output speed.
            feasible = np.flatnonzero(
                (ratios >= 0.45)
                & (ratios <= 1.9)
                & (self.seconds / ratios <= limit * (0.46 if mode == 1 else 0.88))
            )
            if len(feasible):
                index = int(rng.choice(feasible))
                speed = ratios[index]
                matched_speed = True
        clip = self.clips[index]
        target, text = self.audio(index), clip.text
        if clip.id in self.marks and (mode >= 9 or (matched_speed and rng.random() < 0.60)):
            from neural_decoder.retime_marks import retime_marks

            target = retime_marks(
                target, 8000, self.marks[clip.id], speed if matched_speed else rng.uniform(0.7, 1.6), rng
            )
        elif speed != 1:
            target = self.tempo(target, speed, 8000)
        tokens = encode_reference(text, extended=self.extended)
        if mode == 1:
            turns = rng.integers(2, 5) if stress else 2
            for turn in range(1, turns):
                gap = rng.uniform(0.28, 0.85)
                remaining = limit - len(target) / 8000 - gap
                if remaining <= self.seconds.min():
                    break
                eligible = self.seconds <= remaining
                # Prefer nearby later traffic in the original capture, where available.
                after = self.starts - (clip.render_start_seconds + clip.end / clip.rate)
                nearby = eligible & (self.captures == clip.capture) & (after >= 0) & (after < 75)
                options = np.flatnonzero(
                    nearby if stress and nearby.any() and rng.random() < 0.7 else eligible
                )
                next_index = int(rng.choice(options))
                other, clip = self.audio(next_index), self.clips[next_index]
                bed = np.zeros(round(gap * 8000), np.float32)
                if stress:
                    noise = self.noise[int(rng.integers(len(self.noise)))]
                    pos = rng.integers(len(noise) - len(bed) + 1)
                    bed = noise[pos : pos + len(bed)].copy()
                    bed *= 0.08 * target.std() / max(1e-6, bed.std())
                target = np.concatenate((target, bed, other))
                text += " " + clip.text
                tokens = tokens[:-1] + encode_reference(clip.text, extended=self.extended)
        clean = target
        if mode in (2, 3, 4):
            # A quieter adjacent station, shifted as an analytic signal to avoid an image tone.
            if mode == 2:
                other, _ = self.real(rng, limit, exclude=clip.sha)
            else:
                cfg = create_default_config("clean").morse
                cfg.sample_rate = 8000
                cfg.multi_segment_probability = 0
                cfg.hf_noise_probability = 0
                literal = "".join(rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"), size=4))
                other, _, _ = generate_sample(cfg, rng=rng, text=literal, wpm=rng.uniform(18, 40))
                if mode == 4:  # Synthetic foreground with a real competing station.
                    target, other = other, target
                    text, tokens = literal, encode_reference(literal)
            delta = rng.choice([-1, 1]) * rng.uniform(35, 190)
            shift = carrier(target, 8000) + delta - carrier(other, 8000)
            other = (hilbert(other) * np.exp(2j * np.pi * shift * np.arange(len(other)) / 8000)).real
            clean = target
            target = mix(target, other, rng.uniform(4, 14), rng)
        if mode in (6, 7, 8, 10):
            f = carrier(target, 8000)
            if mode in (6, 8):
                blocks = np.array_split(target, max(1, round(len(target) / rng.uniform(2400, 6400))))
                target = np.concatenate(
                    [self.tempo(block, rng.uniform(0.77, 1.28), 8000) for block in blocks]
                )
            clean = target
            noise = rng.normal(size=len(target))
            width = rng.uniform(150, 440)
            band = [max(50, f - width / 2), f + width / 2]
            receiver = butter(3, band, fs=8000, btype="bandpass", output="sos")
            target = mix(target, sosfilt(receiver, noise), rng.uniform(-4, 10), rng)
        if mode in (4, 5) or rng.random() < 0.35:
            noise = self.noise[int(rng.integers(len(self.noise)))]
            target = mix(target, noise, rng.uniform(-7, 12), rng)
        target = target / max(1.0, np.max(np.abs(target)))
        if len(target) / 8000 > limit:
            # Reject the generated foreground as a unit, preserving complete labels.
            target, text = self.real(rng, limit)
            tokens = encode_reference(text, extended=self.extended)
            clean = target
        row = front(target.astype(np.float32), 8000), tokens, text
        return (*row, clean) if return_clean else row
