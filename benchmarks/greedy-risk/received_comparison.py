"""Compare the frozen receiver with released greedy v3 on the registered off-air pool."""

import argparse
import json
import math
import sys
from collections import Counter
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np

from received_pool import read, reference, sha, whole_windows

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "greedy-field"))
from results import PI_SLOWDOWN, simulated_pi_lags


def original_intervals(sessions):
    # Count each ordered bootstrap draw exactly. Grouping by the repeated source
    # indices keeps the eight-session calculation small without Monte Carlo error.
    rows = list(sessions.values())
    n = len(rows)
    weighted = []
    for draw in combinations_with_replacement(range(n), n):
        chars, previous, selected = [
            sum(rows[i][k] for i in draw) for k in ("characters", "v3_edits", "edits")
        ]
        if chars == 0:
            continue
        count = math.factorial(n) // math.prod(
            math.factorial(v) for v in Counter(draw).values()
        )
        weighted.append(
            (100 * selected / chars, 100 * (selected - previous) / chars, count)
        )
    total = sum(r[2] for r in weighted)

    def interval(column):
        ordered = sorted(weighted, key=lambda r: r[column])
        bounds = []
        for probability in (0.025, 0.975):
            mass = 0
            for r in ordered:
                mass += r[2]
                if mass >= probability * total:
                    bounds.append(r[column])
                    break
        return bounds

    return dict(
        selected_cer_percent_95=interval(0),
        paired_delta_percentage_points_95=interval(1),
        nonempty_draws=total,
        all_draws=n**n,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/greedy-risk/final"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    registered = Path(__file__).with_name("received-pool.json")
    pool = read(registered)
    benchmarks = registered.parent.parent
    if pool != reference():
        raise ValueError("The received-only membership changed")
    sessions, cases, conditions = {}, Counter(), {}
    simulated, block_ms = [], []
    for stem, directory in (
        ("confirmation", "conversation-released-comparison"),
        ("replication", "released-comparison"),
    ):
        ids = {r["id"] for r in pool["cases"] if r["corpus"] == stem}
        if stem == "confirmation":
            labels = read(benchmarks / "continuous-field/confirmation-conditions.json")[
                "cases"
            ]
        else:
            labels = {
                r["id"]: r["characters"]
                for r in read(benchmarks / "receiver-views/replication.json")["cases"]
            }
        lock = args.root / "frozen" / (stem + "-lock.json")
        old = args.root / directory
        comparison = read(old / "comparison.json")
        if comparison["selected_lock"] != sha(lock) or read(lock)[
            "received_pool_sha256"
        ] != sha(registered):
            raise ValueError("Paired results came from a different registered receiver")
        mode = stem + "-unpaced.jsonl"
        with (
            (old / mode).open(encoding="utf8") as f,
            (args.root / mode).open(encoding="utf8") as g,
            (args.root / (stem + "-paced.jsonl")).open(encoding="utf8") as h,
        ):
            for previous, selected, live in zip(
                map(json.loads, f), map(json.loads, g), map(json.loads, h), strict=True
            ):
                for k in ("id", "source", "expected", "characters", "input_frames"):
                    if previous[k] != selected[k] or selected[k] != live[k]:
                        raise ValueError(
                            "The two receivers had different inputs or references"
                        )
                if selected["id"] not in ids:
                    continue
                ids.remove(selected["id"])
                simulated.extend(simulated_pi_lags(selected, live))
                block_ms.extend(selected["block_work_ms"])
                for mark in live["ledger"]:
                    if "index" not in mark:
                        continue
                    key = labels[live["id"]][mark["index"]]
                    if key["symbol"] != mark["expected"]:
                        raise ValueError(
                            "Condition annotation and scored character differ"
                        )
                    for name in key.get("conditions", []):
                        group = {
                            "weak": "weak signal",
                            "irregular_gaps": "irregular timing",
                        }.get(name, name)
                        conditions.setdefault(group, Counter())[mark["status"]] += 1
                sessions.setdefault(selected["source"], Counter()).update(
                    cases=1,
                    characters=selected["characters"],
                    v3_edits=previous["edits"],
                    edits=selected["edits"],
                )
                change = selected["edits"] - previous["edits"]
                outcome = (
                    "equal" if change == 0 else ("fewer" if change < 0 else "more")
                )
                cases[outcome] += 1
        if ids:
            raise ValueError("Missing received-only passages")
    totals = sum(sessions.values(), Counter())
    fast = read(args.root / "received-results.json")["unpaced"]
    if (totals["edits"], totals["characters"], totals["cases"]) != (
        fast["edits"],
        fast["characters"],
        fast["cases"],
    ):
        raise ValueError(
            "Paired statistics disagree with the official received-only score"
        )
    result = dict(
        received_pool=sha(registered),
        totals=totals,
        paired_cases=cases,
        paced_keyed_conditions=conditions,
        sessions=sessions,
        exact_session_bootstrap=original_intervals(sessions),
        uninterrupted=whole_windows(args.root, pool),
        unpaced_blocks=dict(
            count=len(block_ms),
            longer_than_120ms=sum(t > 120 for t in block_ms),
            p95_work_ms=float(np.percentile(block_ms, 95)),
            max_work_ms=max(block_ms),
        ),
        pi5_cpu_estimate=dict(
            workstation_to_pi_slowdown=PI_SLOWDOWN,
            estimated_rtf=fast["rtf"] * PI_SLOWDOWN,
            simulated_p95_ms=float(np.percentile(simulated, 95)) if simulated else None,
            simulated_correct_keys=len(simulated),
        ),
    )
    args.out.write_bytes((json.dumps(result, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
