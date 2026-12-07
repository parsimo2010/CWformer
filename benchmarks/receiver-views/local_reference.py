"""Reconcile the two independent reads of the supplemental local development captures."""

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "greedy-field"))
from reference_archive import adjudicate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="survey.json and blind WAV directory")
    parser.add_argument("--reads", type=Path, default=Path(__file__).with_name("local-reads.json.gz"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with gzip.open(args.reads, "rt", encoding="utf8") as f:
        data = json.load(f)
    mapping = {x["blind_id"]: x for x in json.loads((args.root / "survey.json").read_bytes())}
    first = {r["id"]: r for r in data["a"]["channels"]}
    second = data["b"]["files"]
    if set(mapping) != set(first) or set(first) != set(second):
        raise ValueError("Both readers must examine every channel")
    cases, files, audit = [], [], []
    for name in sorted(first):
        a, b = first[name], second[name]
        path = args.root / "blind" / (name + ".wav")
        signal, rate = sf.read(path, dtype="float32")
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if sha != data["wav_sha256"][name] or rate != 8000:
            raise ValueError("Reviewed WAV changed")
        parts = []
        for span in b["spans"]:
            chars = []
            for c in span["characters"]:
                if c["text"] == " " or (c.get("confirmed") and span["role"] == "primary"):
                    chars.append(c)
                else:
                    chars.append({**c, "text": "[?]", "morse": ""})
            parts.append({**span, "frequency_hz": span["carrier_hz"], "characters": chars})
        report = {
            "a": [{**a, "spans": [{**s, "pitch_hz": s["frequency_hz"]} for s in a["spans"]]}],
            "b": {"spans": parts, "coverage_notes": [b["coverage"], *b["uncertain_activity"]]},
        }
        groups, notes = adjudicate({"id": name}, report, signal, rate, {"bridges": [], "handoffs": []})
        files.append({"path": path.name, "sha256": sha})
        for row in groups:
            row.update(path=path.name, source=mapping[name]["source"], tags=["local development", "20 m"])
            cases.append(row)
        audit.append(notes)
    # Assert unique source RF, time and keyed symbol across overlapping channel renders.
    seen = {}
    for row in cases:
        name = Path(row["path"]).stem
        for key in row["characters"]:
            rf = mapping[name]["frequency_offset_hz"] + key["pitch"] - 700
            group = seen.setdefault((row["source"], key["symbol"]), [])
            if any(
                abs(t - key["end"]) < 0.035 and abs(hz - rf) < 32 and other != name
                for t, hz, other in group
            ):
                raise ValueError(f"Duplicate source character across receiver channels: {row['id']} {key}")
            group.append((key["end"], rf, name))
    out = {
        "corpus": "supplemental-local-development",
        "files": files,
        "cases": cases,
        "survey": list(mapping.values()),
        "audit": audit,
        "reader_archive_sha256": hashlib.sha256(args.reads.read_bytes()).hexdigest(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(out, separators=(",", ":")) + "\n").encode())
    print(
        len(cases), sum(len(r["text"]) for r in cases), sum(len(r["characters"]) for r in cases), flush=True
    )


if __name__ == "__main__":
    main()
