"""Continuous multi-sender CW tests with cold-start controls for the incoming sender."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import re
from unittest.mock import patch

import numpy as np
from scipy.signal import butter, hilbert, sosfilt
import soundfile as sf
import torch

from morse_table import ENCODE_TABLE
from neural_decoder.field_data import catalog, read_clip, resample
from neural_decoder.hybrid_audio import carrier
from neural_decoder.listen_field import decoding_options, live_decoder
from neural_decoder.latency_eval import aligned_matches
from neural_decoder.select_field import digest
from neural_decoder.train_field import distance, load_model, normalize

RATE = 8000
SEED = 431619


@dataclass
class Turn:
    source: str
    text: str
    pitch: float
    wpm: float | None
    audio: np.ndarray
    clip_id: str | None = None


def symbols(text):
    return re.findall(r"<[A-Z]+>|[^ ]", normalize(text))


def error_positions(ref, hyp):
    """Assign substitutions/deletions to reference symbols, insertions to the next symbol."""
    m, n = len(ref), len(hyp)
    d = np.zeros((m + 1, n + 1), dtype=int)
    d[:, 0], d[0, :] = np.arange(m + 1), np.arange(n + 1)
    for i, a in enumerate(ref, 1):
        for j, b in enumerate(hyp, 1):
            d[i, j] = min(d[i - 1, j - 1] + (a != b), d[i - 1, j] + 1, d[i, j - 1] + 1)
    errors = np.zeros(m, dtype=int)
    i, j = m, n
    while i or j:
        if i and j and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            errors[i - 1] += ref[i - 1] != hyp[j - 1]
            i, j = i - 1, j - 1
        elif i and d[i, j] == d[i - 1, j] + 1:
            errors[i - 1] += 1
            i -= 1
        else:
            if m:
                errors[min(i, m - 1)] += 1
            j -= 1
    return errors


def virtual_turn(rng, text, b, pitch, wpm):
    # Paddle A and hand-timed B have distinct dash lengths, spacing and edge shapes.
    unit = RATE * 1.2 / wpm
    pieces = []
    for ci, char in enumerate(text):
        if ci:
            pieces.append(np.zeros(round(unit * (3.4 if b else 3) * rng.uniform(0.94, 1.06))))
        for mi, mark in enumerate(ENCODE_TABLE[char]):
            if mi:
                pieces.append(np.zeros(round(unit * (0.86 if b else 1))))
            nominal = 1 if mark == "." else (2.65 if b else 3.04)
            duration = round(unit * nominal * np.exp(rng.normal(0, 0.13 if b else 0.025)))
            t = np.arange(duration) / RATE
            edge = np.minimum(1.0, np.minimum(t, t[-1] - t) / (0.006 if b else 0.003))
            phase = 2 * np.pi * (pitch * t + (0.058 if b else 0.016) * (1 - np.exp(-t / 0.017)))
            pieces.append(np.maximum(0.0, edge) ** 1.6 * np.sin(phase))
    return Turn(
        "hand-timed B" if b else "paddle A", text, pitch, wpm, np.concatenate(pieces).astype("float32")
    )


def assemble(name, turns, rng, synthetic=False, adjacent=False):
    parts, marks, cursor = [], [], 0
    for i, turn in enumerate(turns):
        if i:
            gap = np.zeros(round(RATE * rng.uniform(0.19, 0.43)), dtype="float32")
            parts.append(gap)
            cursor += len(gap)
        marks.append(
            dict(
                source=turn.source,
                text=normalize(turn.text),
                pitch_hz=round(turn.pitch, 1),
                wpm=turn.wpm,
                start=cursor,
                end=cursor + len(turn.audio),
                clip_id=turn.clip_id,
            )
        )
        parts.append(turn.audio)
        cursor += len(turn.audio)
    x = np.concatenate(parts).astype("float32")
    if synthetic:
        t = np.arange(len(x)) / RATE
        x *= (0.82 + 0.18 * np.cos(2 * np.pi * 0.35 * t)).astype("float32")
        noise = sosfilt(
            butter(3, [350, 1180], fs=RATE, btype="bandpass", output="sos"), rng.normal(size=len(x))
        )
        x += noise.astype("float32") * ((0.12 if adjacent else 0.045) / np.std(noise))
        if adjacent:
            rival = virtual_turn(rng, "7K2X9Z1N8R4A6" * 6, False, turns[0].pitch + 103, 31).audio
            start = round(0.45 * RATE)
            n = min(len(x) - start, len(rival))
            x[start : start + n] += 0.36 * rival[:n]
    # Quantize once. Both decoders and the downloadable WAV use the same samples.
    pcm = np.rint(x * (0.72 * 32767 / max(np.max(np.abs(x)), 1e-8))).astype("<i2")
    return name, pcm, marks


def fixtures(path, count):
    clips, _ = catalog(path)
    rng = np.random.default_rng(SEED)
    alphabet = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
    for regime in ("matched-pitch-speed", "pitch-speed-jump", "adjacent-keyed-station"):
        for case in range(count):
            base_pitch, base_wpm = rng.uniform(590, 770), rng.uniform(19, 25)
            turns = []
            for i in range(5):
                b = i % 2
                if regime == "pitch-speed-jump":
                    f, w = (base_pitch + 175 * b, base_wpm * (1.55 if b else 0.80))
                else:
                    f, w = (
                        base_pitch + b * (23 if regime == "adjacent-keyed-station" else 3),
                        base_wpm + 0.7 * b,
                    )
                text = "".join(rng.choice(alphabet, rng.integers(4, 7)))
                turns.append(virtual_turn(rng, text, b, f, w))
            yield assemble(
                f"{regime}/{case:02d}",
                turns,
                rng,
                synthetic=True,
                adjacent=regime == "adjacent-keyed-station",
            )

    raw = json.loads(path.read_bytes())["recordings"]
    stations = {}
    for rec in raw:
        rf = rec.get("channel", {}).get("rf_hz")
        for c in rec["clips"]:
            f = c.get("measurements", {}).get("tone_hz")
            if rf and f:
                stations[c["id"]] = rf, f
    pool = [
        c
        for c in clips
        if c.split == "test"
        and c.id in stations
        and c.wpm
        and 1.5 <= c.frames / c.rate <= 8
        and 3 <= len(symbols(c.text)) <= 14
    ]
    for condition in ("matched", "changed"):
        for case in range(count):
            turns, used = [], set()
            c = pool[rng.integers(len(pool))]
            for i in range(5):
                rf, f = stations[c.id]
                turns.append(Turn(f"RF {rf:.1f} Hz", c.text, f, c.wpm, read_clip(path.parent, c), c.id))
                used.add(c.sha)
                if i == 4:
                    break
                eligible = [k for k in pool if k.sha not in used and abs(stations[k.id][0] - rf) >= 1500]
                if condition == "matched":
                    eligible = [
                        k for k in eligible if abs(stations[k.id][1] - f) <= 20 and abs(k.wpm - c.wpm) <= 3
                    ]
                else:
                    eligible = [
                        k for k in eligible if abs(stations[k.id][1] - f) >= 80 and abs(k.wpm - c.wpm) >= 5
                    ]
                if not eligible:
                    break
                c = eligible[rng.integers(len(eligible))]
            if len(turns) >= 2:
                yield assemble(f"field-RF-{condition}/{case:02d}", turns, rng)

    hold = [c for c in clips if c.split == "original_holdout"]
    source_ids = ("dod-23735-hand-key", "freesound-165450-offair-402000", "freesound-347147-paddle")
    groups = [[c for c in hold if c.id.startswith(prefix)] for prefix in source_ids]
    for condition in ("original", "shared-700-Hz"):
        for case in range(3):
            turns = []
            for i in range(5):
                index = (case + i) % 3
                group = groups[index]
                c = group[(i + case) % len(group)]
                x = read_clip(path.parent, c)
                f = carrier(x, RATE)
                if condition == "shared-700-Hz":
                    x = (hilbert(x) * np.exp(2j * np.pi * (700 - f) * np.arange(len(x)) / RATE)).real.astype(
                        "float32"
                    )
                    f = 700.0
                turns.append(Turn(source_ids[index], c.text, f, c.wpm, x, c.id))
            yield assemble(f"recorded-operators-{condition}/{case:02d}", turns, rng)


def recorded_qso_replays(catalog_path, recordings):
    """Original on-air switches documented in MorseDecode's Utah benchmark notes."""
    records = {r["id"]: r for r in json.loads(catalog_path.read_bytes())["recordings"]}
    # Absolute seconds in each original receiver recording. Same-pitch stations
    # handed back to each other during the gap from 132.34 to 132.52 seconds.
    rows = [
        (
            "044640",
            1.42,
            25.2,
            28.0,
            747,
            833,
            "K9UIY",
            "NF7N",
            "VY TIRENG <BT> SOWL C S U HW IT GOES TMW <AR> NF7N K9UIY K",
            "D NF7N",
        ),
        ("044904", 0.0, 26.1, 32.87, 700, 584, "K3PR", "W2GLN", "Q DE K3PR K3PR CQ DE K3PR K", "K3PR K3PR"),
        (
            "044904",
            34.37,
            44.6,
            85.94,
            584,
            700,
            "W2GLN",
            "K3PR",
            "W2GLN W2GLN K",
            "RR W2GLN DE K3PR GE TNX CALL UR 57N 57N QTH TRENTON , TX TRENT",
        ),
        (
            "124156",
            89.34,
            132.43,
            151.35,
            743,
            743,
            "N8CT",
            "WA3UCR",
            ", DID YOU GET A CHANCE TO LOOK AT PAULS VIDEO OF HIS TRACKING PLANES PROGRAM? BK",
            "R RYES I DID, VERY IMPRESSIVE ES HE IS A",
        ),
    ]
    for i, (suffix, first, change, end, fa, fb, a, b, before, after) in enumerate(rows):
        record = records["utah-20261119-" + suffix]
        path = recordings / record["file"]
        if digest(path) != record["sha256"]:
            raise ValueError(f"Original receiver recording differs from the catalog: {path}")
        start, switch, stop = [round(t * RATE) for t in (first, change, end)]
        pcm, fs = sf.read(path, start=start, stop=stop, dtype="int16")
        if fs != RATE or pcm.ndim != 1 or len(pcm) != stop - start:
            raise ValueError("Expected complete original 8 kHz mono field samples")
        reviewed = " ".join(
            c["text"] for c in record["clips"] if c["start_frame"] >= start and c["end_frame"] <= stop
        )
        if normalize(" ".join((before, after))) != normalize(reviewed):
            raise ValueError("Natural handoff reference differs from the reviewed catalog")
        turns = [
            dict(
                source=src,
                text=normalize(txt),
                pitch_hz=f,
                wpm=None,
                start=l - start,
                end=h - start,
                recording_id=record["id"],
                source_start=l,
                source_end=h,
            )
            for src, txt, f, l, h in [(a, before, fa, start, switch), (b, after, fb, switch, stop)]
        ]
        yield f"development-on-air/{i:02d}-{suffix}", pcm, turns


def neural_reader(model, startup_ms):
    options = decoding_options(model)

    def decode(x):
        d = live_decoder(model, 120, seeded_crop=startup_ms == 160, **options)
        out = [d.feed(x[i : i + d.n]) for i in range(0, len(x), d.n)]
        return normalize("".join(out) + d.flush())

    return decode


def april_reader(directory, threads):
    import onnxruntime as ort

    spec = importlib.util.spec_from_file_location("cwformer_v02_release", directory / "inference_onnx.py")
    release = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(release)
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    constructor = ort.InferenceSession
    with patch.object(
        ort, "InferenceSession", side_effect=lambda p, providers: constructor(p, options, providers=providers)
    ):
        d = release.CWFormerStreamingONNX(str(directory / "cwformer_streaming_fp32.onnx"))

    def decode(x):
        d.reset()
        x = resample(x, RATE, d.sample_rate)
        block = round(d.sample_rate * d.chunk_ms / 1000)
        for i in range(0, len(x), block):
            d.feed_audio(x[i : i + block])
        d.flush()
        return normalize(d.get_full_text())

    return decode


def compare(reader, pcm, turns):
    x = pcm.astype("float32") / 32768

    def decode(audio):
        return reader(np.pad(audio, (round(0.16 * RATE), round(0.5 * RATE))))

    heard = decode(x)
    ref = " ".join(t["text"] for t in turns)
    aligned = error_positions(symbols(ref), symbols(heard))
    totals = dict(
        sessions=1,
        switches=len(turns) - 1,
        characters=len(ref),
        edits=distance(ref, heard),
        prefix_symbols=0,
        prefix_edits=0,
        prefix_exact=0,
        cold_prefix_edits=0,
        cold_prefix_exact=0,
    )
    offset = len(symbols(turns[0]["text"]))
    details = []
    for turn in turns[1:]:
        target = symbols(turn["text"])
        k = min(3, len(target))
        cold = decode(x[turn["start"] : turn["end"]])
        cold_err = int(error_positions(target, symbols(cold))[:k].sum())
        err = int(aligned[offset : offset + k].sum())
        totals["prefix_symbols"] += k
        totals["prefix_edits"] += err
        totals["prefix_exact"] += int(err == 0)
        totals["cold_prefix_edits"] += cold_err
        totals["cold_prefix_exact"] += int(cold_err == 0)
        offset += len(target)
        details.append(dict(prefix="".join(target[:k]), errors=err, cold_errors=cold_err, cold_text=cold))
    return totals, dict(text=heard, handoffs=details)


def recovery_counts(turns, heard):
    reference = [s for turn in turns for s in symbols(turn["text"])]
    recognized = {i for i, _ in aligned_matches(reference, symbols(heard))}
    offset = len(symbols(turns[0]["text"]))
    totals = dict(no_matching_symbol=0, leading_unmatched_symbols=0)
    for turn in turns[1:]:
        count = len(symbols(turn["text"]))
        first = next((i for i in range(count) if offset + i in recognized), count)
        totals["no_matching_symbol"] += first == count
        totals["leading_unmatched_symbols"] += first
        offset += count
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--april-release", type=Path, help="Unpacked v0.2.0 cwformer-onnx.zip")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--render", type=Path, help="Write session WAVs. The JSON report contains turn sample bounds."
    )
    parser.add_argument("--count", type=int, default=8, help="Streams per synthetic / RF condition")
    parser.add_argument(
        "--recorded-qso-only",
        type=Path,
        metavar="RECORDINGS",
        help="Replay four documented on-air switches from original Utah development recordings",
    )
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--startup-silence-ms", type=int, choices=(0, 160),
        help="Override the checkpoint startup, for example 0 for the historical fixture convention",
    )
    args = parser.parse_args()
    if min(args.count, args.threads) < 1:
        parser.error("Use positive case and thread counts")
    torch.set_num_threads(args.threads)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    model = load_model(args.checkpoint, torch.device("cpu"))
    startup_ms = args.startup_silence_ms
    if startup_ms is None:
        startup_ms = getattr(model, "decoder_defaults", {}).get("startup_silence_ms", 0)
    if startup_ms not in (0, 160):
        raise ValueError("Unknown checkpoint startup")
    readers = {"v3": neural_reader(model, startup_ms)}
    if args.april_release:
        readers["april"] = april_reader(args.april_release, args.threads)
    results = {key: defaultdict(lambda: defaultdict(int)) for key in readers}
    detail = []
    sessions = (
        recorded_qso_replays(args.catalog, args.recorded_qso_only)
        if args.recorded_qso_only
        else fixtures(args.catalog, args.count)
    )
    for name, pcm, turns in sessions:
        case = dict(id=name, rate=RATE, seconds=len(pcm) / RATE, turns=turns, decoders={})
        for key, reader in readers.items():
            counts, case["decoders"][key] = compare(reader, pcm, turns)
            counts.update(recovery_counts(turns, case["decoders"][key]["text"]))
            for group in ("all", name.split("/")[0]):
                for metric, v in counts.items():
                    results[key][group][metric] += v
        if args.render:
            wav = args.render / (name + ".wav")
            wav.parent.mkdir(exist_ok=True, parents=True)
            sf.write(wav, pcm, RATE, subtype="PCM_16")
        detail.append(case)
        print(name, flush=True)
    report = dict(
        seed=SEED,
        partition="development replay" if args.recorded_qso_only else "held field and synthetic",
        catalog_sha256=digest(args.catalog),
        checkpoint_sha256=digest(args.checkpoint),
        startup_silence_ms=startup_ms,
        threads=args.threads,
        interop_threads=torch.get_num_interop_threads(),
        chunk_ms=120,
        april_sha256=digest(args.april_release / "cwformer_streaming_fp32.onnx")
        if args.april_release
        else None,
        results=results,
        cases=detail,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps({key: values["all"] for key, values in results.items()}))


if __name__ == "__main__":
    main()
