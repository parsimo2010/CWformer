"""Measure a frozen greedy receiver on independently labeled, time-stamped recordings."""

import argparse
import json
import platform
import re
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import scipy
import soundfile as sf
import torch

from neural_decoder.greedy_receiver import (
    CHUNK_MS,
    THREADS,
    acoustic_model,
    receive_file,
)
from neural_decoder.latency_eval import edit_alignment
from neural_decoder.select_field import digest
from neural_decoder.train_field import normalize


def symbols(text):
    return re.findall(r"<[A-Z]+>|[^ ]", normalize(text))


def native_end(case, info):
    """Resolve a review-grid EOF to the physical last sample before starting replay."""
    first = round(case["start"] * info.samplerate)
    stop = info.frames if case["end"] is None else round(case["end"] * info.samplerate)
    if not 0 <= first < min(stop, info.frames):
        raise ValueError(f"Invalid native replay window {case['id']}")
    if stop <= info.frames:
        return case["end"], 0
    duration = info.frames / info.samplerate
    if case["end"] - duration > 1 / 8000 or any(
        c["end"] is not None and c["end"] > duration for c in case["characters"]
    ):
        raise ValueError(f"Reference extends outside native audio {case['id']}")
    return duration, stop - info.frames


def score_case(case, replay):
    expected = normalize(case["text"])
    observed = normalize("".join(e["text"] for e in replay.events))
    ref = [c["symbol"] for c in case["characters"]]
    if symbols(expected) != ref:
        raise ValueError(f"Reference symbols differ from transcript: {case['id']}")
    outputs = [(s, e) for e in replay.events for s in symbols(e["text"])]
    hyp = [s for s, _ in outputs]
    if symbols(observed) != hyp:
        raise ValueError("Emission split inside a keyed symbol")
    # Audio-frontier time is the same on paced and unpaced replay. It only breaks
    # ties among minimum-edit paths, including a deletion in a run of equal letters.
    frontiers = np.asarray(
        [e["received_frames"] * replay.seconds / replay.frames + case["start"] for _, e in outputs]
    )
    ends = np.asarray([c["end"] for c in case["characters"]], dtype=float)
    penalty = np.nan_to_num(np.abs(ends[:, None] - frontiers[None, :]), nan=0.0)
    errors = [0] * len(ref)
    ledger = []
    pos = 0
    for i, j in edit_alignment(ref, hyp, np.rint(1000 * penalty).astype(np.int64)):
        if i is None:
            if errors:
                errors[min(pos, len(errors) - 1)] += 1
            mark = {"status": "insertion"}
        else:
            pos = i + 1
            endpoint = case["characters"][i]["end"]
            earliest = case["characters"][i].get(
                "start", case["characters"][i - 1]["end"] if i else case["start"]
            )
            mark = {"index": i, "expected": ref[i], "end": endpoint}
            if j is None or ref[i] != hyp[j]:
                errors[i] += 1
                mark["status"] = "deletion" if j is None else "substitution"
            elif outputs[j][1]["eof"]:
                mark["status"] = "eof_only"
            elif endpoint is None:
                mark["status"] = "unverified_end"
            elif earliest is not None and frontiers[j] < earliest - 0.020:
                mark["status"] = "before_reference"
                errors[i] += 1
            else:
                mark["status"] = "timed"
                mark["latency_ms"] = 1000 * (outputs[j][1]["wall_s"] - (endpoint - case["start"]))
        if j is not None:
            symbol, event = outputs[j]
            mark.update(output_index=j, observed=symbol, wall_s=event["wall_s"], eof=event["eof"])
        ledger.append(mark)
    handoffs = []
    for i in case.get("handoffs", []):
        if not 0 < i < len(ref):
            raise ValueError(f"Invalid handoff index: {case['id']} {i}")
        next_turn = next((j for j in case["handoffs"] if j > i), len(ref))
        stop = min(next_turn, i + 3)
        handoffs.append(
            {
                "index": i,
                "expected": ref[i:stop],
                "edits": sum(errors[i:stop]),
                "prefix_length": stop - i,
                "exact": not any(errors[i:stop]),
            }
        )
    edits = Counter()
    for i, j in edit_alignment(expected, observed):
        if i is None:
            edits["insertions"] += 1
        elif j is None:
            edits["deletions"] += 1
        elif expected[i] != observed[j]:
            edits["substitutions"] += 1
    return {
        "id": case["id"],
        "source": case["source"],
        "tags": case.get("tags", []),
        "expected": expected,
        "observed": observed,
        "edits": sum(edits.values()),
        "edit_types": dict(edits),
        "characters": len(expected),
        "audio_seconds": replay.seconds,
        "input_frames": replay.frames,
        "source_start": case["start"],
        "elapsed": replay.elapsed,
        "handoffs": handoffs,
        "ledger": ledger,
        "emissions": replay.events,
    }


def aggregate(rows, paced):
    seconds = sum(r["audio_seconds"] for r in rows)
    elapsed = sum(r["elapsed"] for r in rows)
    chars = sum(r["characters"] for r in rows)
    edits = sum(r["edits"] for r in rows)
    summary = {
        "cases": len(rows),
        "seconds": seconds,
        "elapsed": elapsed,
        "edits": edits,
        "characters": chars,
        "cer": edits / chars if chars else None,
    }
    summary["edit_types"] = {
        k: sum(r["edit_types"].get(k, 0) for r in rows)
        for k in ("insertions", "deletions", "substitutions")
    }
    if not paced:
        summary["rtf"] = elapsed / seconds
        return summary
    ledger = [m for r in rows for m in r["ledger"]]
    lags = [m["latency_ms"] for m in ledger if m["status"] == "timed"]
    statuses = Counter(m["status"] for m in ledger)
    handoffs = [h for r in rows for h in r["handoffs"]]
    summary.update(
        statuses=dict(statuses),
        reference_keyed=sum("index" in m for m in ledger),
        negative_lags=sum(lag < 0 for lag in lags),
        correct_in_stream_within_800_ms=sum(0 <= lag < 800 for lag in lags),
        latency_ms_p50_p95_p99=np.percentile(lags, [50, 95, 99]).tolist() if lags else [],
        handoffs=len(handoffs),
        complete_prefixes=sum(h["prefix_length"] == 3 for h in handoffs),
        exact_three_symbol_prefixes=sum(h["exact"] and h["prefix_length"] == 3 for h in handoffs),
        shorter_prefixes=[h for h in handoffs if h["prefix_length"] < 3],
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True, help="Frozen manifest/checkpoint hashes")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--paced", action="store_true")
    parser.add_argument("--compare", type=Path, help="Prior unpaced result from this lock")
    args = parser.parse_args()
    lock = json.loads(args.lock.read_bytes())
    if digest(args.manifest) != lock["manifest"] or digest(args.checkpoint) != lock["checkpoint"]:
        raise ValueError("Model or reference manifest changed since lock")
    if (
        lock["chunk_ms"] != CHUNK_MS
        or lock["threads"] != THREADS
        or lock["interop_threads"] != 1
        or lock["torch"] != str(torch.__version__)
        or lock["libsndfile"] != sf.__libsndfile_version__
        or lock["numpy"] != np.__version__
        or lock.get("scipy", scipy.__version__) != scipy.__version__
        or lock.get("soundfile", sf.__version__) != sf.__version__
        or lock["python"] != platform.python_version()
    ):
        raise ValueError("Frozen runtime settings changed")
    manifest = json.loads(args.manifest.read_bytes())
    formats = {}
    for entry in manifest["files"]:
        if digest(args.audio_root / entry["path"]) != entry["sha256"]:
            raise ValueError(f"Input file changed: {entry['path']}")
        formats[entry["path"]] = sf.info(args.audio_root / entry["path"])
    if not manifest["cases"] or len({r["id"] for r in manifest["cases"]}) != len(manifest["cases"]):
        raise ValueError("Empty manifest or duplicate replay identifiers")
    bounds = {c["id"]: native_end(c, formats[c["path"]]) for c in manifest["cases"]}
    startup = time.perf_counter()
    model = acoustic_model(args.checkpoint)
    cold_s = time.perf_counter() - startup
    startup_ms = model.decoder_defaults.get("startup_silence_ms", 0)
    if startup_ms != lock.get("startup_silence_ms", 0):
        raise ValueError("Frozen acoustic startup differs from the model")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    rows = []
    with ExitStack() as files:
        transcript = files.enter_context(args.out.with_suffix(".txt").open("w", encoding="utf8"))
        detail = files.enter_context(args.out.with_suffix(".jsonl").open("w", encoding="utf8"))
        for case in manifest["cases"]:
            replay = receive_file(
                model,
                args.audio_root / case["path"],
                transcript,
                start=case["start"],
                end=bounds[case["id"]][0],
                channel=case.get("channel", 0),
                paced=args.paced,
                record=True,
            )
            transcript.write("\n")
            row = score_case(case, replay)
            if not args.paced:
                for mark in row["ledger"]:
                    mark.pop("latency_ms", None)
                    if mark["status"] == "timed":
                        mark["status"] = "correct"
                row["block_ms_p50_p95_p99"] = (
                    1000 * np.percentile(replay.block_seconds, [50, 95, 99])
                ).tolist()
                row["blocks"] = len(replay.block_seconds)
                row["overruns"] = sum(d > CHUNK_MS / 1000 for d in replay.block_seconds)
                row["setup_ms"] = 1000 * replay.setup_seconds
                row["block_work_ms"] = [round(1000*d,4) for d in replay.block_seconds]
            detail.write(json.dumps(row, separators=(",", ":")) + "\n")
            detail.flush()
            rows.append(row)
    summary = aggregate(rows, args.paced)
    groups = sorted({x for r in rows for x in [r["source"], *r["tags"]]})
    result = {
        "lock": digest(args.lock),
        "scorer_sha256": digest(Path(__file__)),
        "review_eof_padding_frames": {k: n for k, (_, n) in bounds.items() if n},
        "paced": args.paced,
        "runtime": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "libsndfile": sf.__libsndfile_version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "soundfile": sf.__version__,
            "cpu": platform.processor(),
            "os": platform.platform(),
            "threads": THREADS,
            "interop_threads": torch.get_num_interop_threads(),
            "chunk_ms": CHUNK_MS,
            "startup_silence_ms": startup_ms,
        },
        "cold_model_seconds": cold_s,
        "all": summary,
        "slices": {
            key: aggregate([r for r in rows if key in (r["source"], *r["tags"])], args.paced)
            for key in groups
        },
    }
    if args.compare:
        other = json.loads(args.compare.read_bytes())
        if other["lock"] != result["lock"] or other["paced"] or not args.paced:
            raise ValueError("Expected the matching unpaced replay")
        with args.compare.with_suffix(".jsonl").open(encoding="utf8") as stream:
            prior = {r["id"]: [e["text"] for e in r["emissions"]] for r in map(json.loads, stream)}
        result["same_copy_as_unpaced"] = prior == {
            r["id"]: [e["text"] for e in r["emissions"]] for r in rows
        }
        if not result["same_copy_as_unpaced"]:
            raise ValueError("Pacing changed the transcription")
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
