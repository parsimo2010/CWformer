"""Measure character emission delay against synthesised, sample-exact mark ends."""

import argparse
import json
from pathlib import Path
import re
import time

import numpy as np
import torch

from morse_generator import MORSE_TABLE
from neural_decoder.listen_field import live_decoder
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


def edit_alignment(reference, emitted, timing_penalty=None):
    """Minimize edits. Optional sample-time costs resolve ambiguous matched repetitions."""
    n = len(emitted)
    trace = np.zeros((len(reference)+1, n+1),dtype=np.uint8)
    trace[:,0],trace[0,:] = 1,2
    previous = [(j,0,0) for j in range(n+1)]
    for i, expected in enumerate(reference,1):
        current = [(i,0,0)]
        for j, observed in enumerate(emitted,1):
            edits, matches, timing = previous[j-1]
            same = expected == observed
            if same and timing_penalty is not None:
                matches -= 1
                timing += timing_penalty[i-1,j-1]
            diag = (edits + (not same),matches,timing)
            up = (previous[j][0]+1,*previous[j][1:])
            left = (current[-1][0]+1,*current[-1][1:])
            best = min(diag,up,left)
            trace[i,j] = 0 if diag == best else 1 if up == best else 2
            current.append(best)
        previous = current
    i, j = len(reference), len(emitted)
    pairs = []
    while i or j:
        if trace[i,j] == 0:
            pairs.append((i-1, j-1))
            i, j = i-1, j-1
        elif trace[i,j] == 1:
            pairs.append((i-1, None))
            i -= 1
        else:
            pairs.append((None, j-1))
            j -= 1
    return pairs[::-1]


def aligned_matches(reference, emitted):
    """Recover equal symbols in a minimum-edit alignment, preferring the diagonal on ties."""
    return [(i, j) for i, j in edit_alignment(reference, emitted)
            if i is not None and j is not None and reference[i] == emitted[j]]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("--chunk-ms", type=int, default=120)
    p.add_argument("--beam", type=int)
    p.add_argument("--text-prior")
    p.add_argument("--prior-weight", type=float)
    p.add_argument("--blank-bias", type=float, default=0.0)
    p.add_argument("--space-bias", type=float, default=0.0)
    p.add_argument("--focus-mix", type=float, default=0.)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    model = load_model(a.checkpoint, torch.device("cpu"))
    from neural_decoder.listen_field import decoding_options
    options = decoding_options(model, a.beam, a.text_prior, a.prior_weight)
    sr = model.config.mel.sample_rate
    rng = np.random.default_rng(2931)
    report, matched_lags = [], []
    total_marks = 0
    for wpm in (12, 22, 35, 50):
        for snr in (16, 4):
            for phrase in ("CQ DE N0XYZ N0XYZ", "R 5NN UTU 73", "HH5 EESI J1XH"):
                wave, ends = message(phrase, sr, wpm, 705, snr, rng)
                decoder = live_decoder(model, a.chunk_ms, focus_mix=a.focus_mix, blank_bias=a.blank_bias,
                                       space_bias=a.space_bias, **options)
                events, output = [], ""
                for i in range(0, len(wave), decoder.n):
                    begin = time.perf_counter()
                    new = decoder.feed(wave[i:i+decoder.n])
                    cost = time.perf_counter() - begin
                    events.extend([min(i+decoder.n, len(wave)) / sr + cost] * len(re.findall(r"<[A-Z]+>|[^ ]", new)))
                    output += new
                tokens = re.findall(r"<[A-Z]+>|[^ ]", output)
                matches = aligned_matches(phrase.replace(" ", ""), tokens)
                matched_lags.extend(1000 * (events[j] - ends[i] / sr) for i, j in matches)
                total_marks += len(ends)
                output += decoder.flush()
                exact = normalize(output) == phrase and len(events) == len(ends)
                lag = [round(1000*(t - e / sr), 2) for t, e in zip(events, ends)] if exact else []
                report.append({"wpm": wpm, "awgn_db": snr, "expected": phrase,
                               "observed": normalize(output), "exact_in_stream": exact, "lags_ms": lag})
    lags = [x for row in report for x in row["lags_ms"]]
    result = json.dumps({"exact_cases": sum(row["exact_in_stream"] for row in report), "cases": len(report),
                      "matched_in_stream": len(matched_lags), "reference_marks": total_marks,
                      "matched_lag_ms_p50_p95_p99": np.percentile(matched_lags,[50,95,99]).tolist() if matched_lags else None,
                      "scored_characters": len(lags), "lag_ms_p50_p95_p99": np.percentile(lags, [50,95,99]).tolist()
                      if lags else None, "cases_detail": report}, indent=2)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(result + "\n", encoding="utf8")
    print(result)


if __name__ == "__main__":
    main()
