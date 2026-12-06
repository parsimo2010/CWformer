"""Paired synthetic test of literal neural copy, independent of the training renderer."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

import numpy as np
from scipy.signal import butter, sosfilt
import torch

from neural_decoder.alphabet import EXTENDED_CODES
from neural_decoder.field_data import Features
from neural_decoder.field_eval import transcribe
from neural_decoder.train_field import distance, load_model, normalize, pack
from morse_table import ENCODE_TABLE

CODE = ENCODE_TABLE | {f"<{k}>" if len(k) > 1 else k: v for k, v in EXTENDED_CODES.items()}
RATE = 8000


def keyed(text, pitch, wpm, uneven, rng):
    unit = 1.2 / wpm
    cursor = 0.28
    spans = []
    for wi, word in enumerate(text.split()):
        for ci, token in enumerate(re.findall(r"<[A-Z]+>|.", word)):
            if ci:
                cursor += 3 * unit * (rng.uniform(0.56, 1.55) if uneven else 1)
            for j, mark in enumerate(CODE[token]):
                if j:
                    cursor += unit * (rng.uniform(0.65, 1.4) if uneven else 1)
                start = cursor
                cursor += unit * (1 if mark == "." else 3) * (rng.uniform(0.71, 1.29) if uneven else 1)
                spans.append((round(start * RATE), round(cursor * RATE)))
        cursor += 7 * unit
    n = spans[-1][1] + round(0.52 * RATE)
    signal = np.zeros(n)
    on = np.zeros(n, dtype=bool)
    for a, b in spans:
        t = np.arange(b - a) / RATE
        fade = 0.7 + 0.3 * np.sin(2 * np.pi * (a / RATE + t) * 0.37)
        envelope = np.minimum(1.0, np.minimum(t, (b - a - 1) / RATE - t) / 0.0035)
        # Independent oscillator restart, with a small onset chirp.
        phase = rng.uniform(0, 2 * np.pi) + 2 * np.pi * (pitch * t + 0.09 * (1 - np.exp(-t / 0.016)))
        signal[a:b] = np.sin(phase) * np.sin(envelope * np.pi / 2) ** 2 * fade
        on[a:b] = True
    return signal, on


def fixture(seed, regime):
    rng = np.random.default_rng(seed)
    alphabet = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
    words = ["".join(rng.choice(alphabet, size=rng.integers(3, 7))) for _ in range(2)]
    if regime == "extended":
        words.insert(1, rng.choice(["@", "-", ":", "<HH>", "<SN>", "<SOS>", "'"]))
    text = " ".join(words)
    pitch, wpm = rng.uniform(425, 985), rng.uniform(10, 46)
    x, on = keyed(text, pitch, wpm, regime in ("uneven", "combined"), rng)
    power = np.mean(x[on] ** 2)
    bandwidth = rng.uniform(400, 720)
    noise = sosfilt(
        butter(4, [pitch - bandwidth / 2, pitch + bandwidth / 2], btype="bandpass", fs=RATE, output="sos"),
        rng.normal(size=len(x)),
    )
    f = np.fft.rfftfreq(len(x), 1 / RATE)
    band = np.abs(f - pitch) <= 125
    noise_power = 2 * np.sum(np.abs(np.fft.rfft(noise)[band]) ** 2) / len(x) ** 2
    db = rng.uniform(-1, 5) if regime in ("weak", "combined") else rng.uniform(14, 24)
    margin_db = rng.uniform(5, 10)
    x += noise * np.sqrt(power * 10 ** (-db / 10) / noise_power)
    if regime in ("qrm", "combined"):
        rival = "".join(rng.choice(alphabet, size=20))
        y, mask = keyed(
            rival, pitch + rng.choice([-1, 1]) * rng.uniform(55, 155), rng.uniform(17, 37), False, rng
        )
        delay = round(0.38 * RATE)
        length = min(len(x) - delay, len(y))
        x[delay : delay + length] += y[:length] * np.sqrt(
            power * 10 ** (-margin_db / 10) / np.mean(y[mask] ** 2)
        )
    return (x * 0.65 / max(abs(x))).astype(np.float32), text


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--count", type=int, default=48, help="Cases per condition")
    p.add_argument("--beam", type=int)
    p.add_argument("--text-prior", type=Path)
    p.add_argument("--prior-weight", type=float)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.count < 1 or args.threads < 1:
        p.error("Evaluate at least one case per condition with a positive thread count")
    torch.set_num_threads(args.threads)
    model = load_model(args.checkpoint, torch.device("cpu"))
    from neural_decoder.listen_field import decoding_options

    options = decoding_options(model, args.beam, args.text_prior, args.prior_weight)
    front = Features(model.config.mel)
    report = {}
    for regime in ("clean", "weak", "uneven", "qrm", "combined", "extended"):
        tally = defaultdict(int)
        for start in range(0, args.count, 4):
            cases = [fixture(870921 + i, regime) for i in range(start, min(start + 4, args.count))]
            rows = [(front(x, RATE), [], text) for x, text in cases]
            data, lengths, _, _ = pack(rows)
            probs = model.forward_features(data)[0].transpose(0, 1).numpy()
            for (_, ref), lp, n in zip(cases, probs, lengths):
                hyp = normalize(transcribe(lp[:n], model, **options))
                tally["edits"] += distance(ref, hyp)
                tally["characters"] += len(ref)
                tally["exact"] += int(ref == hyp)
                tally["clips"] += 1
        report[regime] = dict(tally, cer=tally["edits"] / tally["characters"])
        print(regime, report[regime], flush=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
