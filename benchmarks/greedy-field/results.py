"""Summarize matched-paced replay and export a per-reference error and EOF ledger."""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.with_suffix(".jsonl").open(encoding="utf8") as f:
        yield from map(json.loads, f)


PI_SLOWDOWN = 2979 / 785


def simulated_pi_lags(fast, live):
    """Scale measured CPU work while retaining the original paced block arrivals."""
    rate = round(fast["input_frames"] / fast["audio_seconds"])
    block = round(rate * 0.120)
    finish = fast["setup_ms"] * 0.001 * PI_SLOWDOWN
    delivered = {}
    for i, work in enumerate(fast["block_work_ms"], 1):
        frames = min(i * block, fast["input_frames"])
        finish = max(frames / rate, finish) + 0.001 * work * PI_SLOWDOWN
        delivered[frames] = finish
    when = []
    for event in fast["emissions"]:
        tokens = re.findall(r"<[A-Z]+>|[^ ]", event["text"])
        when.extend([event["received_frames"]] * len(tokens))
    return [
        1000 * (delivered[when[m["output_index"]]] - (m["end"] - live["source_start"]))
        for m in live["ledger"] if m["status"] == "timed"
    ]


def summarize(root, stem):
    unpaced_file = root / (stem + "-unpaced.json")
    paced_file = root / (stem + "-paced.json")
    unpaced, paced = read(unpaced_file), read(paced_file)
    if unpaced["lock"] != paced["lock"] or not paced["same_copy_as_unpaced"]:
        raise ValueError("Reports must use identical configuration and delivered copy")
    a, b = unpaced["all"], paced["all"]
    if (a["edits"], a["characters"]) != (b["edits"], b["characters"]):
        raise ValueError("Score changed between modes")
    # These are single-core scores on the same Geekbench 6.4 benchmark family. Apply
    # the ratio to busy CPU work only; source time and radio symbol duration stay fixed.
    slowdown = PI_SLOWDOWN
    lags = []
    with (
        (root / (stem + "-misses.csv")).open("w", encoding="utf8", newline="") as missed,
        (root / (stem + "-eof-only.csv")).open("w", encoding="utf8", newline="") as eof,
    ):
        columns = ["case", "index", "expected", "end", "status", "observed", "wall_s"]
        writers = [csv.DictWriter(f, fieldnames=columns, extrasaction="ignore") for f in (missed, eof)]
        for writer in writers:
            writer.writeheader()
        for fast, live in zip(rows(unpaced_file), rows(paced_file), strict=True):
            if fast["id"] != live["id"]:
                raise ValueError("Replay order changed")
            lags.extend(simulated_pi_lags(fast, live))
            for m in live["ledger"]:
                status = m["status"]
                if status in ("substitution", "deletion", "before_reference", "unverified_end", "eof_only"):
                    writers[int(status == "eof_only")].writerow({"case": live["id"], **m})
    measured = b["latency_ms_p50_p95_p99"]
    gates = {
        "cer_below_9_percent": 100 * a["edits"] < 9 * a["characters"],
        "rtf_below_one": a["rtf"] < 1,
        "paced_p95_below_800_ms": bool(measured) and measured[1] < 800,
    }
    return {
        "unpaced": a,
        "cold_model_load_seconds": unpaced["cold_model_seconds"],
        "rtf_including_one_cold_model_load": (a["elapsed"] + unpaced["cold_model_seconds"]) / a["seconds"],
        "paced": b,
        "same_copy": True,
        "gates": gates,
        "all_three": all(gates.values()),
        "pi5_cpu_estimate": {
            "workstation_to_pi_slowdown": slowdown,
            "estimated_rtf": a["rtf"] * slowdown,
            "simulated_p95_ms": float(np.percentile(lags, 95)) if lags else None,
            "assumption": "Constant x86-to-AArch64 slowdown applied to full block work, two threads; paced arrivals and queueing simulated. No device timing.",
            "workstation_proxy": "https://browser.geekbench.com/v6/cpu/13643863",
            "pi5_proxy": "https://browser.geekbench.com/v6/cpu/11949508",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/strict-field"))
    args = parser.parse_args()
    out = {name: summarize(args.root, name) for name in ("archive", "20m")}
    (args.root / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")
    for name, report in out.items():
        print(
            name,
            report["unpaced"]["cer"],
            report["unpaced"]["rtf"],
            report["paced"]["latency_ms_p50_p95_p99"],
        )


if __name__ == "__main__":
    main()
