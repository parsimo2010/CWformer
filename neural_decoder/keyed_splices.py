"""Compose new transmissions from the measured complex envelopes of real keyed characters."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import butter, hilbert, sosfilt, sosfiltfilt

from neural_decoder.field_data import (
    decode_token,
    encode_reference,
    read_clip,
    resample,
)
from neural_decoder.sender_timing import CODES

RATE = 8000


@dataclass(frozen=True)
class Character:
    clip: str
    token: int
    marks: tuple
    unit: float


class KeyedSplices:
    def __init__(self, root, clips, annotations, noise, donors=None):
        self.donors = donors
        self.root = Path(root)
        self.noise = noise
        self.clips = {
            c.id: c for c in clips if c.split == "train" and c.id in annotations
        }
        self.annotations = annotations
        self.lowpass = butter(4, 95, fs=RATE, output="sos")
        groups = defaultdict(lambda: defaultdict(list))
        self.templates = []
        for c in self.clips.values():
            r = annotations[c.id]
            if r["sha"] != c.sha:
                raise ValueError("Marked donor differs from training PCM")
            tokens = encode_reference(c.text, extended=True)[1:-1]
            letters = [tok for tok in tokens if tok != 1]
            codes = [CODES[decode_token(t).strip("<>")] for t in letters]
            edges = np.rint(np.asarray(r["edges_ms"]) * RATE / 1000).astype(int)
            if sum(map(len, codes)) != len(edges) or len(r["ends_ms"]) != len(letters):
                continue
            k = 0
            for token, code in zip(letters, codes):
                part = edges[k : k + len(code)]
                k += len(code)
                unit = np.median(
                    (part[:, 1] - part[:, 0])
                    / np.array([3 if d == "-" else 1 for d in code])
                )
                if (
                    part[0, 0] < 0
                    or part[-1, 1] > round(c.frames * RATE / c.rate)
                    or not 100 <= unit <= 1800
                    or np.any(part[:, 1] <= part[:, 0])
                ):
                    continue
                groups[c.capture][token].append(
                    Character(c.id, token, tuple(map(tuple, part)), float(unit))
                )
            if len(letters) >= 3:
                self.templates.append(tokens)
        self.groups = {s: g for s, g in groups.items() if len(g) >= 5}
        self.sources = sorted(self.groups)
        if len(self.sources) < 2 or not self.templates:
            raise ValueError("Need real keyed donors from multiple training sessions")

    @lru_cache(maxsize=128)
    def baseband(self, clip_id):
        c = self.clips[clip_id]
        x = self.donors.read(c) if self.donors is not None else read_clip(self.root, c)
        wave = resample(x, c.rate, RATE)
        pitch = self.annotations[clip_id]["pitch"]
        carrier = np.exp(-2j * np.pi * pitch * np.arange(len(wave)) / RATE)
        return sosfiltfilt(self.lowpass, hilbert(wave) * carrier).astype(np.complex64)

    def character(self, donor, unit):
        base = self.baseband(donor.clip)
        left, right = donor.marks[0][0], donor.marks[-1][1]
        guard = round(0.010 * RATE)
        a, b = max(0, left - guard), min(len(base), right + guard)
        env = base[a:b].copy()
        support = np.zeros(len(env), dtype=np.float32)
        # Keep the observed attack, release, fading and detuning in every element.
        # A short cosine outside each measured closure removes unrelated key-up RF.
        for onset, end in donor.marks:
            i, j = max(a, onset - guard), min(b, end + guard)
            t = np.arange(i, j)
            distance = np.maximum.reduce([onset - t, t - end, np.zeros_like(t)])
            gain = 0.5 + 0.5 * np.cos(np.pi * np.minimum(1, distance / guard))
            support[i - a : j - a] = np.maximum(support[i - a : j - a], gain)
        env *= support
        scale = np.clip(unit / donor.unit, 0.48, 2.1)
        pos = np.arange(max(1, round(len(env) * scale))) / scale
        stretched = np.interp(pos, np.arange(len(env)), env)
        level = max(1e-5, np.percentile(np.abs(stretched), 85))
        marks = [
            (round((i - a) * scale), round((j - a) * scale)) for i, j in donor.marks
        ]
        return stretched / level, marks

    def turn(self, rng, count, carrier, source):
        group = self.groups[source]
        template = self.templates[int(rng.integers(len(self.templates)))]
        start = int(rng.integers(len(template)))
        tokens = template[start:] + [1] + template[:start]
        alphabet = sorted(group)
        unit = RATE * 1.2 / np.exp(rng.uniform(np.log(10), np.log(48)))
        gaps = rng.uniform(0.75, 1.35, 2) * np.array([3, 7])
        wave = np.zeros(count, dtype=np.complex64)
        pos = round(RATE * rng.uniform(0.08, 0.24))
        text, keys = [], []
        word = False
        while pos < count:
            if not tokens:
                tokens = [1, *self.templates[int(rng.integers(len(self.templates)))]]
            token = tokens.pop(0)
            if token == 1:
                word = bool(text)
                continue
            if token not in group:
                token = alphabet[int(rng.integers(len(alphabet)))]
            donor = group[token][int(rng.integers(len(group[token])))]
            env, edges = self.character(donor, unit * rng.uniform(0.94, 1.06))
            if not keys and pos + len(env) + RATE * 0.12 > count:
                donor = min(
                    (d for options in group.values() for d in options),
                    key=lambda d: (d.marks[-1][1] - d.marks[0][0])
                    * np.clip(unit / d.unit, 0.48, 2.1),
                )
                token = donor.token
                env, edges = self.character(donor, unit)
            if keys:
                pos += round(unit * gaps[int(word)] * rng.uniform(0.85, 1.15))
            if pos + len(env) + RATE * 0.12 > count:
                break
            wave[pos : pos + len(env)] = env
            if word:
                text.append(" ")
            symbol = decode_token(token)
            text.append(symbol)
            keys.append(
                dict(
                    symbol=symbol,
                    marks=[(pos + i, pos + j) for i, j in edges],
                    donor=donor.clip,
                    source=source,
                    pitch=carrier,
                )
            )
            pos += len(env)
            word = False
        phase = 2 * np.pi * carrier * np.arange(count) / RATE
        return (wave * np.exp(1j * phase)).real.astype(np.float32), "".join(text), keys

    def waveform(self, seed, seconds=6.69):
        rng = np.random.default_rng(seed)
        n = round(RATE * seconds)
        first, second = rng.choice(self.sources, size=2, replace=False)
        carrier = (
            rng.uniform(360, 1250) if rng.random() < 0.80 else rng.uniform(1250, 2900)
        )
        switch = rng.random() < 0.35
        boundary = int(rng.uniform(0.38, 0.65) * n) if switch else n
        wave, text, keys = self.turn(rng, boundary, carrier, first)
        if switch:
            other, msg, following = self.turn(
                rng, n - boundary, rng.uniform(380, 1450), second
            )
            for k in following:
                k["marks"] = [(i + boundary, j + boundary) for i, j in k["marks"]]
            wave = np.concatenate((wave, other))
            text = (text + " " + msg).strip()
            keys.extend(following)
        # The audio and labels stay complete even when a slow donor did not fit the remainder.
        occupied = np.zeros(n, dtype=bool)
        for key in keys:
            for i, j in key["marks"]:
                occupied[i:j] = True
        if not occupied.any():
            raise ValueError(
                "No complete source character fitted in the synthetic recording"
            )
        key_power = np.mean(wave[occupied] ** 2)
        record = self.noise[int(rng.integers(len(self.noise)))]
        start = int(rng.integers(len(record) - n + 1))
        noise = record[start : start + n].copy()
        # Receiver noise is concentrated around the new passband; keep its measured time variation.
        floor = sosfilt(
            butter(
                3,
                [max(30, carrier - 250), carrier + 250],
                fs=RATE,
                btype="bandpass",
                output="sos",
            ),
            noise,
        )
        measured = sosfilt(
            butter(
                3,
                [carrier - 125, carrier + 125],
                fs=RATE,
                btype="bandpass",
                output="sos",
            ),
            floor,
        )
        snr = rng.uniform(-3, 19)
        mixed = wave + floor * np.sqrt(
            key_power * 10 ** (-snr / 10) / max(1e-12, np.mean(measured**2))
        )
        qrm = None
        if rng.random() < 0.55:
            rival_hz = carrier + rng.choice([-1, 1]) * rng.uniform(45, 190)
            rival, _, rival_keys = self.turn(rng, n, rival_hz, second)
            if rival_keys:
                active = np.concatenate(
                    [rival[i:j] for k in rival_keys for i, j in k["marks"] if j > i]
                )
                qrm = rng.uniform(4, 14)
                mixed += rival * np.sqrt(
                    key_power * 10 ** (-qrm / 10) / max(1e-12, np.mean(active**2))
                )
        gain = rng.uniform(0.15, 0.85) / max(1e-6, np.max(np.abs(mixed)))
        return (
            (mixed * gain).astype(np.float32),
            text,
            dict(keys=keys, snr=snr, qrm=qrm, boundary=boundary),
        )
