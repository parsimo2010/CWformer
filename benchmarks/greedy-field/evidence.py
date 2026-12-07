"""Collect the frozen run, per-character ledgers and training records for the release."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import torch


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def training(root, selection):
    arms = sorted({Path(row["path"]).parent for row in selection["candidates"][1:]})
    results = []
    for arm in arms:
        log = arm / "log.txt"
        with log.open(encoding="utf8") as lines:
            records = [json.loads(line) for line in lines if line.startswith("{")]
        trace = [r for r in records if "valid" in r]
        snapshots = {}
        for name in ("best", "final-ema"):
            path = arm / (name + ".pt")
            entry = next(r for r in selection["candidates"] if Path(r["path"]) == path)
            if sha(path) != entry["sha256"]:
                raise ValueError(f"Acoustic candidate changed: {path}")
            with path.open("rb") as stream:
                header = torch.load(stream, weights_only=True, map_location="meta")
            snapshots[name] = dict(step=header["step"], **entry)
            if name == "best":
                args = header["args"]
        if trace[-1]["step"] != args["steps"] or trace[-1]["step"] != snapshots["final-ema"]["step"]:
            raise ValueError(f"Incomplete training history: {arm}")
        results.append(
            {
                "run": arm.resolve().relative_to(root.resolve()).as_posix(),
                "hardware": records[0],
                "args": args,
                "validation": trace,
                "cpu_fp32_candidates": snapshots,
                "log_sha256": sha(log),
            }
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/strict-field"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    selection = read(root / "selection.json")
    model = root / "cwformer-field-greedy.pt"
    checkpoint_sha = sha(model)
    modules = [("archive", "archive"), ("20m", "published_20m")]
    files = [root / "selection.json", root / "20m.json", root / "results.json", root / "handoffs.json"]
    comparison = root / "published-baseline"
    files.extend(
        comparison / name
        for name in (
            "20m-unpaced.json",
            "20m-unpaced.jsonl",
            "startup-development.json",
            "20m-published-convention.json",
            "20m-published-convention.jsonl",
        )
    )
    for stem, lock_name in modules:
        lock = root / "frozen" / (lock_name + "-lock.json")
        frozen = read(lock)
        if frozen["checkpoint"] != checkpoint_sha or frozen["selection"] != sha(root / "selection.json"):
            raise ValueError(f"Recorded configuration differs from release: {lock}")
        files.append(lock)
        for mode in ("paced", "unpaced"):
            report = root / (stem + "-" + mode + ".json")
            if read(report)["lock"] != sha(lock):
                raise ValueError(f"Replay differs from frozen configuration: {report}")
            files.extend([report, report.with_suffix(".jsonl"), report.with_suffix(".txt")])
        files.extend(root / (stem + "-" + suffix + ".csv") for suffix in ("misses", "eof-only"))
    summary = training(root, selection)
    files.extend(root / record["run"] / "log.txt" for record in summary)
    reports = {
        "training.json": (json.dumps(summary, indent=2) + "\n").encode(),
        "sha256.json": (
            json.dumps(
                {model.name: checkpoint_sha, **{p.relative_to(root).as_posix(): sha(p) for p in files}},
                indent=2,
            )
            + "\n"
        ).encode(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".partial")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=7) as bundle:
        for file in files:
            bundle.write(file, file.relative_to(root).as_posix())
        for name, payload in reports.items():
            bundle.writestr(name, payload)
    with zipfile.ZipFile(temporary) as bundle:
        if bad_member := bundle.testzip():
            raise ValueError(f"Invalid archived evidence: {bad_member}")
    temporary.replace(args.out)
    print(args.out, sha(args.out), len(summary), "training arms", flush=True)


if __name__ == "__main__":
    main()
