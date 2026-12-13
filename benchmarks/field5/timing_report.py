"""Summarize the registered off-air clock, handoffs and a separate Pi 5 projection."""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for name in ("greedy-field", "greedy-risk"):
    sys.path.insert(0, str(HERE.parent / name))
sys.path.insert(0, str(HERE.parents[1]))
from received_pool import measure, reference, whole_windows
from results import PI_SLOWDOWN, simulated_pi_lags

from neural_decoder.rf_pairs import sha256


def read(path):
    return json.loads(path.read_bytes())


def timing(root):
    pool = reference()
    if pool != read(HERE.parent / "greedy-risk/received-pool.json"):
        raise ValueError("Registered received-only membership changed")
    summary = measure(root, pool)
    projected = []
    block_times = []
    cold_loads = []
    for name in ("confirmation", "replication"):
        ids = {r["id"] for r in pool["cases"] if r["corpus"] == name}
        model = root / "cwformer-field-greedy.pt"
        if sha256(model) != read(root / "frozen" / (name + "-lock.json"))["checkpoint"]:
            raise ValueError("Weight mismatch")
        cold_loads.append(read(root / (name + "-unpaced.json"))["cold_model_seconds"])
        with (
            (root / (name + "-unpaced.jsonl")).open("rb") as fast,
            (root / (name + "-paced.jsonl")).open("rb") as live,
        ):
            for a, b in zip(map(json.loads, fast), map(json.loads, live), strict=True):
                if any(
                    a[k] != b[k] for k in ("id", "source", "input_frames", "expected", "observed")
                ):
                    raise ValueError("Different paced copy or clock")
                if a["id"] in ids:
                    ids.remove(a["id"])
                    projected.extend(simulated_pi_lags(a, b))
                    block_times.extend(a["block_work_ms"])
        if ids:
            raise ValueError("Missing paced observations")
    received = summary["unpaced"]
    if (received["cases"], received["characters"]) != (165, 942):
        raise ValueError("Wrong received-only denominator")
    return dict(
        **summary,
        checkpoint=sha256(model),
        cold_seconds=cold_loads,
        rtf_including_one_cold_load=(received["elapsed"] + max(cold_loads)) / received["seconds"],
        uninterrupted=whole_windows(root, pool),
        work_ms_p50_p95_p99=np.percentile(block_times, [50, 95, 99]).tolist(),
        blocks=len(block_times),
        overruns=sum(t > 120 for t in block_times),
        pi5_cpu_estimate=dict(
            assumption="Same v4 CPU proxy. Constant slowdown per setup and block with paced arrivals and queuing. No Pi measurement.",
            workstation_to_pi_slowdown=PI_SLOWDOWN,
            estimated_rtf=received["rtf"] * PI_SLOWDOWN,
            simulated_p95_ms=float(np.percentile(projected, 95)) if projected else None,
            simulated_correct_keys=len(projected),
        ),
    )


if __name__ == "__main__":
    target = Path("runs/field5/final")
    report = timing(target)
    (target / "received-results.json").write_bytes((json.dumps(report, indent=2) + "\n").encode())
    print(report["unpaced"], report["paced"], report["pi5_cpu_estimate"])
