"""Summarize completed optimizer runs and preserve their actual learning curves."""

import argparse
import hashlib
import json
import statistics
import zipfile
from pathlib import Path


def scan(log):
    rows = []
    for line in log.read_text(encoding="utf8").splitlines():
        if line.startswith("{"):
            rows.append(json.loads(line))
    steps = sorted({r["step"] for r in rows if "step" in r})
    if not steps:
        raise ValueError(f"No optimizer records in {log}")
    valid = [dict(step=r["step"], **r["valid"]) for r in rows if "valid" in r]
    rates = [
        rate
        for r in rows
        if (rate := r.get("steps_per_s", r.get("steps_per_second", 0))) > 0
    ]
    return dict(
        arm=log.parent.name,
        logged_final_step=steps[-1],
        median_logged_updates_per_second=statistics.median(rates) if rates else None,
        validation=valid,
        log=log.as_posix(),
        sha256=hashlib.sha256(log.read_bytes()).hexdigest(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--logs", type=Path, required=True)
    args = p.parse_args()
    studies = {}
    with zipfile.ZipFile(args.logs, "w", zipfile.ZIP_DEFLATED) as bundle:
        for study, directory, count in (
            ("greedy-field", "runs/strict-field/train", 12),
            ("receiver-views", "runs/receiver-views/trials", 12),
            ("continuous-field", "runs/continuous-field/trials", 3),
            ("greedy-risk", "runs/greedy-risk/trials", 3),
        ):
            logs = sorted(Path(directory).glob("*/log.txt"))
            if len(logs) != count:
                raise ValueError(f"Incomplete registered training study {study}")
            studies[study] = [scan(log) for log in logs]
            for log in logs:
                bundle.write(log, log.as_posix())
    updates = {
        name: sum(r["logged_final_step"] for r in runs)
        for name, runs in studies.items()
    }
    report = dict(
        runs=sum(map(len, studies.values())),
        updates=sum(updates.values()),
        updates_by_study=updates,
        studies=studies,
    )
    args.out.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    print(report["runs"], report["updates"], updates)


if __name__ == "__main__":
    main()
