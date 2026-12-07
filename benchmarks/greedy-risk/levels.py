"""Relate the five fixed sessions' keyed-signal levels to the frozen receiver's output."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/greedy-risk/final"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    manifest = HERE.parent / "receiver-views/replication.json"
    refs = json.loads(manifest.read_bytes())
    lock = args.root / "frozen/replication-lock.json"
    scored = json.loads((args.root / "replication-unpaced.json").read_bytes())
    if (
        scored["lock"] != hashlib.sha256(lock.read_bytes()).hexdigest()
        or json.loads(lock.read_bytes())["manifest"]
        != hashlib.sha256(manifest.read_bytes()).hexdigest()
    ):
        raise ValueError("Different receiver or field references")
    with (args.root / "replication-unpaced.jsonl").open(encoding="utf8") as f:
        results = {r["id"]: r for r in map(json.loads, f)}
    data = defaultdict(
        lambda: dict(pitch=[], amplitude=[], normalized_ms=[], outcomes=Counter())
    )
    for name, w in refs["reviewed_windows"].items():
        wav = Path("runs/receiver-views/replication/blind") / (name + ".wav")
        if hashlib.sha256(wav.read_bytes()).hexdigest() != w["sha256"]:
            raise ValueError("Review audio changed")
        x, rate = sf.read(wav, dtype="float32")
        for case in refs["cases"]:
            if case["window"] != name:
                continue
            outcome = {
                m["index"]: m["status"]
                for m in results[case["id"]]["ledger"]
                if "index" in m
            }
            for i, k in enumerate(case["characters"]):
                first = round((k["start"] - w["start"]) * rate)
                size = round(k["mark_ms"][0] * rate / 1000)
                mark = x[first : first + size]
                if len(mark) != size or not size:
                    raise ValueError(
                        "Physical first mark outside its registered window"
                    )
                phasor = np.exp(-2j * np.pi * k["pitch"] * np.arange(size) / rate)
                tone = 2 * abs(np.mean(mark * phasor))
                row = data[case["source"], k["station_mode"]]
                row["amplitude"].append(20 * np.log10(max(1.0e-10, tone)))
                row["pitch"].append(k["pitch"])
                row["outcomes"][outcome[i]] += 1
                row["normalized_ms"].extend(
                    t / (3 if m == "-" else 1)
                    for t, m in zip(k["mark_ms"], k["code"], strict=True)
                )
    rows = [
        dict(
            source=source,
            station_mode=mode,
            keyed=len(d["pitch"]),
            median_hz=float(np.median(d["pitch"])),
            median_first_mark_coherent_dbfs=float(np.median(d["amplitude"])),
            median_dit_equivalent_ms=float(np.median(d["normalized_ms"])),
            outcomes=d["outcomes"],
        )
        for (source, mode), d in sorted(data.items())
    ]
    args.out.write_bytes(
        (json.dumps(dict(lock=scored["lock"], rows=rows), indent=2) + "\n").encode()
    )


if __name__ == "__main__":
    main()
