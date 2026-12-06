"""Measure character emission delay against synthesised, sample-exact mark ends."""

import argparse
import json
import re
import time

import numpy as np
import torch

from morse_generator import MORSE_TABLE
from neural_decoder.listen_field import OnlineCW
from neural_decoder.train_field import load_model, normalize


def message(text, sr, wpm, tone, snr, rng):
    unit = sr * 1.2 / wpm
    ends, spans, pos = [], [], float(sr) * .42
    words = text.split()
    for wi, word in enumerate(words):
        for ci, ch in enumerate(word):
            code = MORSE_TABLE[ch]
            for j, element in enumerate(code):
                start = round(pos)
                pos += unit * (1 if element == "." else 3)
                spans.append((start, round(pos)))
                if j < len(code) - 1:
                    pos += unit
            ends.append(round(pos))
            if ci < len(word) - 1:
                pos += 3 * unit
        if wi < len(words) - 1:
            pos += 7 * unit
    n = round(pos + sr * .7)
    t = np.arange(n) / sr
    wave = rng.normal(0, (.35 / np.sqrt(2)) * 10 ** (-snr / 20), n).astype(np.float32)
    carrier = .35 * np.sin(2*np.pi*tone*t)
    for a, b in spans:
        local = np.arange(b-a)
        rise = np.minimum(1, np.minimum(local, b-a-1-local) / (sr*.004))
        wave[a:b] += carrier[a:b] * (0.5 - 0.5*np.cos(np.pi*rise))
    return wave, ends


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("--chunk-ms", type=int, default=120)
    p.add_argument("--beam", type=int, default=1)
    p.add_argument("--blank-bias", type=float, default=0.0)
    p.add_argument("--space-bias", type=float, default=0.0)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    model = load_model(a.checkpoint, torch.device("cpu"))
    sr = model.config.mel.sample_rate
    rng = np.random.default_rng(2931)
    report = []
    for wpm in (12, 22, 35, 50):
        for snr in (16, 4):
            for phrase in ("CQ DE N0XYZ N0XYZ", "R 5NN UTU 73", "HH5 EESI J1XH"):
                wave, ends = message(phrase, sr, wpm, 705, snr, rng)
                decoder = OnlineCW(model, a.chunk_ms, a.beam, blank_bias=a.blank_bias, space_bias=a.space_bias)
                events, output = [], ""
                for i in range(0, len(wave), decoder.n):
                    begin = time.perf_counter()
                    new = decoder.feed(wave[i:i+decoder.n])
                    cost = time.perf_counter() - begin
                    events.extend([min(i+decoder.n, len(wave)) / sr + cost] * len(re.findall(r"<[A-Z]+>|[^ ]", new)))
                    output += new
                output += decoder.flush()
                exact = normalize(output) == phrase and len(events) == len(ends)
                lag = [round(1000*(t - e / sr), 2) for t, e in zip(events, ends)] if exact else []
                report.append({"wpm": wpm, "awgn_db": snr, "expected": phrase,
                               "observed": normalize(output), "exact_in_stream": exact, "lags_ms": lag})
    lags = [x for row in report for x in row["lags_ms"]]
    print(json.dumps({"exact_cases": sum(row["exact_in_stream"] for row in report), "cases": len(report),
                      "scored_characters": len(lags), "lag_ms_p50_p95_p99": np.percentile(lags, [50,95,99]).tolist()
                      if lags else None, "cases_detail": report}, indent=2))


if __name__ == "__main__":
    main()
