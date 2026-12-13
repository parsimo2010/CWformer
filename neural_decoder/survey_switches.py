"""Training-only sender changes between two independently verified real passages."""

import math
from collections import defaultdict

import numpy as np

from neural_decoder.field5_audio import SR, background, clean, schedule
from neural_decoder.field5_data import translate
from neural_decoder.field_data import encode_reference, read_clip
from neural_decoder.survey_objectives import guides

MAX_CLIP = 5 * SR
MIN_KEYS = 3


def mark_power(x, marks):
    """Estimate key-down power at verified mark centers in these receiver samples."""
    bounds = np.rint(marks * SR).astype(int)
    mid = bounds.mean(axis=1).astype(int)
    radius = np.minimum(40, np.diff(bounds).ravel() // 4)
    values = [
        np.mean(x[max(i - r, 0) : min(i + r + 1, len(x))] ** 2) for i, r in zip(mid, radius)
    ]
    power = float(np.median(values))
    if not np.isfinite(power) or power < 1e-12:
        raise ValueError("No key-down energy in paired training clip")
    return power


def join(left, right, a, b, pitches, gap, rng, noise_bank, *, competitor=False):
    """Preserve complete keys and report the exact transition in the training PCM.

    Gap is the number of samples added between complete crops. Existing margins
    in both crops remain. Apply a short fade only inside the two unkeyed margins.
    """
    if gap < 0:
        raise ValueError("The supplementary inter-sender gap cannot be negative")
    p0, p1 = pitches
    f0, f1 = a[1], b[1]
    if not (400 <= min(p0, p1) and max(p0, p1) <= 1000):
        raise ValueError("Pitch outside the training receiver band")
    i = len(left) + gap
    n = i + len(right)
    x = translate(left, p0 - f0)
    y = translate(right, p1 - f1)
    t0 = int(math.ceil(a[0][-1, 1] * SR))
    t1 = int(math.floor(b[0][0, 0] * SR))
    if t0 > len(x) + 1 or t1 < 0 or t1 >= len(y):
        raise ValueError("Key outside the measured clip")
    gain = float(rng.uniform(-13, 7))
    # Keep the two senders independently audible. A common gain is applied
    # after addition, never to the two constituent passages during decoding.
    tpower = mark_power(x, a[0])
    factor = math.sqrt(tpower / mark_power(y, b[0])) * 10 ** (gain / 20)
    z = np.zeros(n, dtype="f")
    z[: len(x)] = x
    z[i:] = y * factor
    for k, half in ((len(x) - t0, z[: len(x)][::-1]), (t1, z[i:])):
        if k > 2:
            size = min(k, 48)
            half[:size] *= np.linspace(0, 1, size)
    noise, _, _ = background(rng, n, (p0 + p1) * 0.5, noise_bank, abs(p0 - p1) + 420)
    db = float(rng.uniform(11, 25))
    z += noise * math.sqrt(
        tpower
        * min(1.0, 10 ** (gain / 10))
        * 10 ** (-db / 10)
        / max(float(np.mean(noise**2)), 1e-12)
    )
    nearby = None
    if competitor:
        # A weaker station in the gap and under the incoming sender, on an
        # unoccupied side of the two carriers. It never starts the stream.
        delta = float(rng.uniform(65, 199))
        hz = min(p0, p1) - delta if rng.random() < 0.5 else max(p0, p1) + delta
        start = round(max(a[0][0, 1] * SR + 80, min(t0, len(x) * rng.uniform(0.38, 0.89))))
        m = n - start
        if m >= 2 * SR:
            keys = schedule(rng, m, rng.uniform(13, 47), {}, rng.random() < 0.2)
            if keys:
                rival, ref = clean(keys, rng, m, hz)
                attenuation = float(rng.uniform(4.5, 15))
                z[start:] += (
                    rival
                    * math.sqrt(tpower * min(1.0, 10 ** (gain / 10)) / ref)
                    * 10 ** (-attenuation / 20)
                )
                nearby = (hz, attenuation, start)
    scale = min(
        10 ** (float(rng.uniform(-33, -9)) / 20) / math.sqrt(tpower),
        0.97 / max(float(np.max(abs(z))), 1e-8),
    )
    z *= scale
    return z, dict(
        left_stop=t0,
        right_start=i + t1,
        seam=i,
        gain=gain,
        pitches=tuple(map(float, pitches)),
        competitor=nearby,
    )


class Switches:
    def __init__(self, survey, noise_bank=(), guide=None):
        self.survey = survey
        self.noise_bank = noise_bank
        self.guide = guides(survey) if guide is None else guide
        pool = defaultdict(list)
        for i, (_, c, label) in enumerate(survey.rows):
            if c.split != "train" or c.rate != SR or c.id not in self.guide:
                raise ValueError("Switches require reviewed training PCM with timing guides")
            if (
                c.frames <= MAX_CLIP
                and c.wpm
                and c.wpm > 0
                and sum(j != 1 for j in label) >= MIN_KEYS
            ):
                pool[c.capture].append(i)
        self.groups = list(pool.values())
        self.eligible = sum(map(len, self.groups))
        if len(self.groups) < 2:
            raise ValueError("Need two different training recordings")

    def example(self, rng, usage):
        x, y = rng.choice(len(self.groups), 2, replace=False)
        first = self.groups[x][rng.integers(len(self.groups[x]))]
        other = self.groups[y]
        second = other[rng.integers(len(other))]
        c0 = self.survey.rows[first][1]
        if rng.random() < 0.55:
            # Bounded resampling makes abrupt changes common even where
            # both recordings have very narrow speed distributions.
            for _ in range(12):
                ratio = self.survey.rows[second][1].wpm / c0.wpm
                if max(ratio, 1 / ratio) >= 1.45:
                    break
                second = other[rng.integers(len(other))]
        c1 = self.survey.rows[second][1]
        if c0.capture == c1.capture or c0.sha == c1.sha:
            raise ValueError("Repeated origin for the incoming sender")

        def load(i):
            folder, c, labels = self.survey.rows[i]
            if labels != encode_reference(c.text, extended=True):
                raise ValueError("Changed reference for a real switch")
            return self.survey.bank.read(i, c) if self.survey.bank else read_clip(folder, c)

        p0 = rng.uniform(477, 927)
        p1 = p0 + rng.uniform(-24, 24) if rng.random() < 0.46 else rng.uniform(451, 948)
        word = 7 * 1.2 / min(c0.wpm, c1.wpm)
        gap = round(SR * rng.uniform(min(0.72, max(0.24, word * 0.85)), 1.28))
        signal, info = join(
            load(first),
            load(second),
            self.guide[c0.id],
            self.guide[c1.id],
            (p0, p1),
            gap,
            rng,
            self.noise_bank,
            competitor=rng.random() < 0.37,
        )
        # One explicit word boundary. Prosigns stay bracketed tokens.
        text = c0.text + " " + c1.text
        labels = encode_reference(text, extended=True)
        if labels != self.survey.rows[first][2][:-1] + self.survey.rows[second][2]:
            raise ValueError("Invalid transition label")
        usage["sender_changes"] += 1
        usage["similar_pitch"] += int(abs(p1 - p0) <= 25)
        usage["abrupt_pitch"] += int(abs(p1 - p0) >= 150)
        usage["abrupt_speed"] += int(max(c1.wpm / c0.wpm, c0.wpm / c1.wpm) >= 1.45)
        usage["weaker_incoming"] += int(info["gain"] < -6)
        usage["adjacent_during_switch"] += int(info["competitor"] is not None)
        usage["switch_keys"] += sum(i != 1 for i in labels)
        return signal, labels, text
