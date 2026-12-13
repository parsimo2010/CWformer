"""Paired, independent, post-lock stress replay on the real incremental receiver.

This is a synthetic diagnostic. No result enters selection. Vary only the
signal level relative to one fixed noise realization across each level sweep.
"""

import argparse
import hashlib
import io
import itertools
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import signal

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))
from morse_generator import MORSE_TABLE

SR = 8000
SPEED = (3, 5, 9, 18, 30, 45, 65, 80)
LEVEL = (-8, -3, 2, 8, 18)
STYLE = ("clock", "hand", "bug", "erratic")
SEED = 19317113
REPEATS = 3
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def code(points):
    return hashlib.sha256(
        json.dumps(points, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def durations(style, rng):
    """Correlate weighting within a sending hand. Preserve the literal source code."""
    weight = rng.uniform(-0.19, 0.19)
    at = 0
    speed = 0

    def sample(kind, nominal):
        nonlocal at, speed
        at += 1
        if style == "clock":
            return nominal
        speed = 0.94 * speed + 0.06 * rng.normal()
        slow = math.exp(np.clip(speed, -0.41, 0.43))
        if style == "bug":
            if kind == "." or kind == "inside":
                return 1 + rng.normal(0, 0.019)
            if kind == "-":
                return rng.uniform(1.9, 4.9) * slow
            return nominal * rng.uniform(0.83, 1.42) * slow
        # Time variations are correlated within a character and across the line.
        drift = 1 + (0.11 if style == "hand" else 0.27) * math.sin(0.29 * at + weight)
        jitter = 0.095 if style == "hand" else 0.21
        biased = nominal + (weight if kind in ".-" else -weight)
        n = biased * math.exp(rng.normal(0, jitter))
        lo, hi = {
            ".": (0.49, 1.58),
            "-": (1.76, 5.1),
            "inside": (0.46, 1.78),
            "letter": (1.92, 5.4),
            "word": (4.6, 14.0),
        }[kind]
        result = min(hi, max(lo, n))
        if style == "erratic" and kind == "inside" and rng.random() < 0.065:
            result += rng.uniform(0.8, 1.65)
        return result * slow * drift

    return sample


def sequence(wpm, style, rep):
    """Independent random groups. Reuse characters and spacing across styles."""
    rng = np.random.default_rng([SEED, rep, wpm, 13])
    clock = np.random.default_rng([SEED, rep, wpm, STYLE.index(style), 19])
    sample = durations(style, clock)
    count = max(9, round(wpm / 1.1))
    interval = 1.2 / wpm
    t = 0.6
    text = ""
    tokens = []
    for i in range(count):
        s = ALPHABET[rng.integers(len(ALPHABET))]
        marks = []
        if i:
            word = i % 5 == 4
            if word:
                text += " "
            t += max(0.009, interval * sample("word" if word else "letter", 7 if word else 3))
        for j, dot in enumerate(MORSE_TABLE[s]):
            if j:
                t += max(0.007, interval * sample("inside", 1))
            end = t + max(0.008, interval * sample(dot, 1 if dot == "." else 3))
            marks.append([round(t * SR), round(end * SR), dot])
            t = end
        tokens.append(marks)
        text += s
    return tokens, text


def signals(wpm, style, rep):
    marks, text = sequence(wpm, style, rep)
    rng = np.random.default_rng([SEED, wpm, STYLE.index(style), rep, 42])
    n = marks[-1][-1][1] + round(0.83 * SR)
    t = np.arange(n) / SR
    mask = np.zeros(n)
    inside = np.zeros(n, dtype=bool)
    for token in marks:
        for a, b, _ in token:
            mask[a:b] = 1.0
            trim = (b - a) // 4
            inside[a + trim : b - trim] = True
    edge = np.hanning(int(rng.integers(12, 29)) * 2 + 1)
    env = signal.convolve(mask, edge / edge.sum(), mode="same", method="direct")
    pitch = (575, 702, 815)[rep]
    phase = 2 * math.pi * (pitch * t + 0.073 * t**2 + 0.29 * np.sin(0.97 * t) + rng.random())
    fades = np.exp(0.36 * np.sin(2.7 * t + 2.1) + 0.18 * np.sin(0.67 * t - 0.7))
    y = np.cos(phase) * env * fades
    y /= np.sqrt(
        np.median(
            [
                np.mean(y[a + (b - a) // 4 : b - (b - a) // 4] ** 2)
                for token in marks
                for a, b, _ in token
            ]
        )
    )
    taps = signal.butter(5, [pitch - 227, pitch + 227], btype="bandpass", fs=SR, output="sos")
    noise = signal.sosfiltfilt(taps, rng.standard_normal(n))
    spectrum = abs(np.fft.rfft(noise)) ** 2
    power = 2 * spectrum[abs(np.fft.rfftfreq(n, 1 / SR) - pitch) <= 125].sum() / n**2
    noise /= np.sqrt(power)
    if not np.isfinite(y).all() or not np.isfinite(noise).all() or not inside.any():
        raise ValueError("Invalid channel")
    for snr in LEVEL:
        x = noise + y * 10 ** (snr / 20)
        x = np.rint(x * 28500 / np.max(abs(x))).astype("<i2")
        yield (
            dict(
                wpm=wpm,
                style=style,
                rep=rep,
                snr=snr,
                pitch=pitch,
                text=text,
                marks=marks,
                frames=n,
                pcm=hashlib.sha256(x).hexdigest(),
            ),
            x,
        )


def cases():
    for wpm, style, rep in itertools.product(SPEED, STYLE, range(REPEATS)):
        yield from signals(wpm, style, rep)


def freeze(dest):
    rows = [r for r, _ in cases()]
    if len({r["pcm"] for r in rows}) != len(rows):
        raise ValueError("Duplicate challenge")
    manifest = dict(version=1, rate=SR, seed=SEED, count=len(rows), cases=rows, code=code(rows))
    if dest.exists() and json.loads(dest.read_bytes()) != manifest:
        raise ValueError("Changed pre-registered challenge")
    dest.write_bytes((json.dumps(manifest, separators=(",", ":")) + "\n").encode())
    print(
        manifest["code"],
        len(rows),
        sum(len(r["text"]) for r in rows),
        sum(r["frames"] for r in rows) / SR,
    )


def score(lock, path, out):
    from neural_decoder.greedy_receiver import acoustic_model, receive
    from neural_decoder.train_field import distance, normalize

    data = json.loads(lock.read_bytes())
    if data["code"] != code(data["cases"]):
        raise ValueError("Changed matrix")
    model = acoustic_model(path)
    result = []
    agg = defaultdict(Counter)
    for reference, (r, pcm) in zip(data["cases"], cases(), strict=True):
        if reference != r:
            raise ValueError("New audio or case order")
        sink = io.StringIO()
        audio = pcm.astype("f") / 32768
        pos = 0

        def read(n):
            nonlocal pos
            part = audio[pos : pos + n]
            pos += len(part)
            return part

        replay = receive(model, read, SR, sink, record=True)
        if pos != replay.frames or pos != r["frames"]:
            raise ValueError("Short replay")
        pred = normalize(sink.getvalue())
        expected = normalize(r["text"])
        row = dict(
            clips=1,
            characters=len(expected),
            edits=distance(expected, pred),
            spaceless=len(expected.replace(" ", "")),
            spaceless_edits=distance(expected.replace(" ", ""), pred.replace(" ", "")),
            exact=int(pred == expected),
        )
        result.append(dict(pcm=r["pcm"], prediction=pred, **row))
        for key in (
            "all",
            "wpm:" + str(r["wpm"]),
            "snr:" + str(r["snr"]),
            "style:" + r["style"],
            f"{r['wpm']}wpm/{r['snr']}dB",
            f"{r['style']}/{r['snr']}dB",
        ):
            agg[key].update(row)
        if len(result) % 20 == 0:
            print(len(result), data["count"], flush=True)
    if len(result) != data["count"]:
        raise ValueError("Incomplete replay")
    payload = dict(
        checkpoint=digest(path),
        challenge=digest(lock),
        script=digest(Path(__file__)),
        groups=agg,
        predictions=result,
    )
    out.write_bytes((json.dumps(payload, indent=2, sort_keys=True) + "\n").encode())
    print(agg["all"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=Path("benchmarks/field5/matrix.json"))
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.freeze:
        if args.checkpoint or args.out:
            p.error("Separate generation from scoring")
        freeze(args.manifest)
    elif args.checkpoint and args.out:
        score(args.manifest, args.checkpoint, args.out)
    else:
        p.error("Use --freeze or --checkpoint and --out")
