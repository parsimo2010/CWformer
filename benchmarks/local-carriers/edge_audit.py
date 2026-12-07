"""Make anonymous passage rereads from original sample clocks without model predictions."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import soundfile as sf

HERE = Path(__file__).resolve().parent
RUN = Path("runs/local-carriers/edges")
COHORTS = {
    "20m-development": ("receiver-views/new-20m-valid", "new-20m/valid", 8),
    "40m-development": ("receiver-views/new-40m-valid", "new-40m/valid", 8),
    "replication": ("receiver-views/replication", "receiver-views/replication", 2),
    "confirmation": ("continuous-field/confirmation", "continuous-field/confirmation", 2),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    folder = RUN / "audio"
    folder.mkdir(exist_ok=True, parents=True)
    registry = {}
    for cohort, (manifest, parent, per_group) in COHORTS.items():
        path = HERE.parent / (manifest + ".json")
        raw = path.read_bytes()
        ref = json.loads(raw)
        groups = defaultdict(list)
        for row in ref["cases"]:
            if row["characters"]:
                groups[(row["source"], len(row["characters"]) <= 3)].append(row)
        for rows in groups.values():
            ordered = sorted(rows, key=lambda r: digest(("crop-edge-review-1|" + r["id"]).encode()))
            for row in ordered[:per_group]:
                key = row["window"]
                native = ref["reviewed_windows"][key]
                infile = Path("runs") / parent / "blind" / (key + ".wav")
                sha = digest(infile.read_bytes())
                if sha != native.get("reader_sha256", native["sha256"]):
                    raise ValueError("Different original acoustic evidence")
                samples, rate = sf.read(infile, dtype="int16")
                base = native.get("start", 0)
                i, j = (round((row[k] - base) * rate) for k in ("start", "end"))
                if rate != 8000 or samples.ndim != 1 or not 0 <= i < j <= len(samples) + 1:
                    raise ValueError("Blind sample clock changed")
                name = digest(("receiver-margin|" + cohort + "|" + row["id"]).encode())[:16]
                dest = folder / (name + ".wav")
                sf.write(dest, samples[i:j], rate, subtype="PCM_16")
                registry[name] = dict(cohort=cohort, manifest=digest(raw), case=row["id"],
                                      source=row["source"], start=base + i / rate,
                                      audio_sha256=digest(dest.read_bytes()))
    target = HERE / "edge-cases.json"
    if target.exists() and json.loads(target.read_bytes()) != registry:
        raise ValueError("Previously chosen edge-audit cases changed")
    target.write_bytes((json.dumps(registry, indent=2, sort_keys=True) + "\n").encode())
    if {p.stem for p in folder.glob("*.wav")} != set(registry):
        raise ValueError("Unexpected audio in blind pack")
    print(len(registry), digest(target.read_bytes()))


if __name__ == "__main__":
    main()
