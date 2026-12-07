"""Publish reproducible training, corpus identities, per-symbol outcomes and model selection."""

import argparse
import hashlib
import json
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from neural_decoder.rf_pairs import sha256
from neural_decoder.checkpoint_io import load_checkpoint
from neural_decoder.field_replay import aggregate
from neural_decoder.select_receiver import LOCAL_ARMS, PHASE_ARMS, RF_ARMS
from neural_decoder.select_contests import ARMS as CONTEST_ARMS
from neural_decoder.train_field import distance, normalize


def read(path):
    return json.loads(path.read_bytes())


def historical_comparison(previous, selected):
    with previous.open(encoding="utf8") as stream:
        baseline = {r["id"]: normalize(r["text"]) for r in map(json.loads, stream)}
    groups = defaultdict(Counter)
    with selected.open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            ref, new = row["expected"], row["observed"]
            old = baseline.pop(row["id"])
            old_edits = distance(ref, old)
            if distance(ref, new) != row["edits"]:
                raise ValueError("Historical replay score and literal copy disagree")
            unspaced = ref.replace(" ", "")
            values = {
                "cases": 1,
                "characters": len(ref),
                "baseline_edits": old_edits,
                "selected_edits": row["edits"],
                "fewer_edits": int(row["edits"] < old_edits),
                "equal_edits": int(row["edits"] == old_edits),
                "more_edits": int(row["edits"] > old_edits),
                "characters_without_spaces": len(unspaced),
            }
            for name, text, edits in (("baseline", old, old_edits), ("selected", new, row["edits"])):
                unspaced_edits = distance(unspaced, text.replace(" ", ""))
                values[name + "_edits_without_spaces"] = unspaced_edits
                values[name + "_spacing_only_cases"] = int(bool(edits) and not unspaced_edits)
                values[name + "_spacing_only_edits"] = edits if not unspaced_edits else 0
            for group in ("all", *row["tags"]):
                groups[group].update(values)
    totals = groups["all"]
    if baseline or (totals["cases"], totals["characters"], totals["baseline_edits"]) != (1174, 8998, 943):
        raise ValueError("The historical comparison requires the complete matched greedy baseline")
    return groups


def audit_stations(manifest, ledger):
    by_id = {r["id"]: r for r in read(manifest)["cases"]}
    slices = defaultdict(Counter)
    delay = defaultdict(list)
    with ledger.open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            case = by_id[row["id"]]
            for item in row["ledger"]:
                if "index" not in item:
                    continue
                ref = case["characters"][item["index"]]
                for mode in [ref["station_mode"], *ref.get("conditions", [])]:
                    slices[mode][item["status"]] += 1
                    if item["status"] == "timed":
                        delay[mode].append(item["latency_ms"])
    return {
        k: {
            "reference_keyed": sum(v.values()),
            "outcomes": dict(v),
            "paced_p95_ms": float(np.percentile(delay[k], 95)) if delay[k] else None,
        }
        for k, v in slices.items()
    }


def complete_turns(manifest, final, stem="replication"):
    groups = defaultdict(set)
    for case in read(manifest)["cases"]:
        modes = {key["station_mode"] for key in case["characters"]}
        group = "mixed" if len(modes) > 1 else next(iter(modes), "unkeyed")
        groups[group].add(case["id"])
    groups["received carrier and unkeyed"] = groups["received carrier"] | groups["unkeyed"]
    summary = {}
    for paced in (False, True):
        mode = "paced" if paced else "unpaced"
        with (final / (stem + "-" + mode + ".jsonl")).open(encoding="utf8") as f:
            rows = {r["id"]: r for r in map(json.loads, f)}
        for group, ids in groups.items():
            if not ids:
                continue
            by_mode = summary.setdefault(group, {})
            by_mode[mode] = aggregate([rows[k] for k in sorted(ids)], paced)
    return summary


def keyed_and_space(ledger):
    edits, size = 0, 0
    with ledger.open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            ref, hyp = [
                re.findall(r"<[A-Z]+>|.", row[k]) for k in ("expected", "observed")
            ]
            size += len(ref)
            edits += distance(ref, hyp)
    return {"edits": edits, "characters_including_spaces": size, "cer": edits / size}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/receiver-views"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    root = args.root
    final = root / "final"
    selection = read(root / "selection.json")
    model = final / "cwformer-field-greedy.pt"
    candidates = {row["path"]: row for row in selection["candidates"]}
    paths = [root / "selection.json", root / "selection-base.json", final / "results.json", final / "handoffs.json"]
    if sha256(paths[1]) != selection["original_selection"]:
        raise ValueError("The original 23-candidate development selection changed")
    synthetic = []
    for arm in (*RF_ARMS, *LOCAL_ARMS, *PHASE_ARMS, *CONTEST_ARMS):
        directory = root / "trials" / arm
        log = directory / "log.txt"
        rows = [
            json.loads(line)
            for line in log.read_text(encoding="utf8").splitlines()
            if line.startswith("{")
        ]
        curve = [r for r in rows if "step" in r and isinstance(r.get("valid"), dict)]
        best = load_checkpoint(directory / "best.pt", map_location="meta")
        retained = candidates[(directory / "best.pt").as_posix()]
        for name in ("best.pt", "final-ema.pt"):
            path = directory / name
            if sha256(path) != candidates[path.as_posix()]["sha256"]:
                raise ValueError("Selection checkpoint changed")
        if curve[-1]["step"] != best["args"]["steps"]:
            raise ValueError("Training trace incomplete")
        synthetic.append(
            {
                "arm": arm,
                "hardware": rows[0],
                "steps": curve[-1]["step"],
                "selected_step": best["step"],
                "args": best["args"],
                "curve": curve,
                "retained_sha256": retained["sha256"],
            }
        )
        paths.append(log)
        if arm.endswith("-with-local") or arm in (*PHASE_ARMS, *CONTEST_ARMS):
            usage = directory / "session-usage.json"
            if read(usage)["step"] != curve[-1]["step"]:
                raise ValueError("Training-capture usage log incomplete")
            paths.append(usage)
            snapshots = sorted((directory / "session-usage-history").glob("*.json"))
            if best["step"] and not any(read(p)["step"] == best["step"] for p in snapshots):
                raise ValueError("Missing development-retained checkpoint source usage")
            paths.extend(snapshots)
    for row in selection["candidates"]:
        paths.extend(
            root / "development-scores" / v["cache"]
            for v in row["development"].values()
        )
    for stem, name in (
        ("replication", "replication"),
        ("archive", "archive"),
        ("20m", "published_20m"),
    ):
        lock = final / "frozen" / (name + "-lock.json")
        if read(lock)["selection"] != sha256(root / "selection.json") or read(lock)[
            "checkpoint"
        ] != sha256(model):
            raise ValueError("Selection, release and freeze diverged")
        paths.append(lock)
        for mode in ("paced", "unpaced"):
            report = final / (stem + "-" + mode + ".json")
            if read(report)["lock"] != sha256(lock):
                raise ValueError("Field replay differs from freeze")
            paths.extend(
                [report, report.with_suffix(".jsonl"), report.with_suffix(".txt")]
            )
        paths.extend(
            final / (stem + "-" + suffix + ".csv") for suffix in ("misses", "eof-only")
        )
    for group in ("new-20m", "new-40m"):
        folder = Path("runs") / group
        paths.extend(
            folder / path
            for path in (
                "train/survey.json",
                "valid/survey.json",
                "train/training.json",
                "train/reviewed-training.json",
            )
        )
    paths.extend(
        [
            root / "train/index.json",
            root / "valid/index.json",
            root / "diagnostic/cases.json",
            root / "contests/map.json",
            root / "contests/training.json",
            root / "contests/train.json",
            root / "contests/valid.json",
        ]
    )
    paths = list(dict.fromkeys(paths))
    modes = audit_stations(HERE / "replication.json", final / "replication-paced.jsonl")
    (final / "replication-station-modes.json").write_bytes(
        (json.dumps(modes, indent=2) + "\n").encode()
    )
    paths.append(final / "replication-station-modes.json")
    received = final / "replication-complete-turns.json"
    received.write_bytes((json.dumps(complete_turns(HERE / "replication.json", final), indent=2) + "\n").encode())
    paths.append(received)
    for name in ("continuous-turns.json", "continuous-paced.txt", "continuous-unpaced.txt"):
        paths.append(final / name)
    tokenized = {
        name: keyed_and_space(final / (name + "-paced.jsonl"))
        for name in ("replication", "archive", "20m")
    }
    secondary = final / "keyed-and-spaces.json"
    secondary.write_bytes((json.dumps(tokenized, indent=2) + "\n").encode())
    paths.append(secondary)
    historical = final / "historical-comparison.json"
    old = Path("runs/strict-field/published-baseline/20m-published-convention.jsonl")
    detailed = historical_comparison(old, final / "20m-unpaced.jsonl")
    historical.write_bytes((json.dumps(detailed, indent=2) + "\n").encode())
    paths.append(historical)
    audit = Path("runs/strict-field/historical-edge-audit")
    fixed_audit = HERE / "workstation/historical-reference-audit.json"
    if read(audit / "results.json") != read(fixed_audit) or read(fixed_audit)["reads"] != sha256(HERE / "historical-reads.json.gz"):
        raise ValueError("The published comparison must include the frozen independent mark audit")
    paths.extend((fixed_audit, audit / "audit.json.gz"))
    comparison = final / "released-comparison"
    paths.extend(
        comparison / name
        for name in (
            "selection.json",
            "replication-lock.json",
            "comparison.json",
            "replication-unpaced.json",
            "replication-unpaced.jsonl",
        )
    )
    checkout = HERE.parents[1]
    members = {
        (p.relative_to(checkout) if p.is_absolute() else p).as_posix(): p
        for p in paths
    }
    traces = json.dumps(synthetic, indent=2).encode()
    checksums = {name: sha256(path) for name, path in sorted(members.items())}
    checksums[model.as_posix()] = sha256(model)
    checksums["training-traces.json"] = hashlib.sha256(traces).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".partial")
    with zipfile.ZipFile(
        temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=7
    ) as f:
        for name, path in sorted(members.items()):
            f.write(path, name)
        f.writestr("training-traces.json", traces)
        f.writestr("sha256.json", json.dumps(checksums, indent=2))
    with zipfile.ZipFile(temporary) as f:
        if error := f.testzip():
            raise ValueError(f"Invalid archive member {error}")
    temporary.replace(args.out)
    print(args.out, sha256(args.out), len(synthetic), len(checksums))


if __name__ == "__main__":
    main()
