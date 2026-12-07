"""Identify development studies that independently selected the same deployed receiver."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    prior = Path("runs/continuous-field/final")
    actual = Path("runs/greedy-risk/final")
    model = "cwformer-field-greedy.pt"
    package = digest(actual / model)
    if digest(prior / model) != package:
        raise ValueError("Study selections produced different acoustic packages")
    reports = read(actual / "results.json")
    rows = {}
    for name, result in (
        ("confirmation", "confirmation"),
        ("replication", "replication"),
        ("published_20m", "20m"),
        ("archive", "archive"),
    ):
        locks = [root / "frozen" / (name + "-lock.json") for root in (prior, actual)]
        before, after = map(read, locks)
        administrative = {"code_revision", "selection", "received_pool_sha256"}
        if {k: v for k, v in before.items() if k not in administrative} != {
            k: v for k, v in after.items() if k not in administrative
        } or after["checkpoint"] != package:
            raise ValueError("The frozen replay or references differ")
        for folder in (
            "neural_decoder",
            "benchmarks/greedy-field",
            "benchmarks/continuous-field",
            "benchmarks/receiver-views",
        ):
            changed = subprocess.check_output(
                [
                    "git",
                    "diff",
                    "--name-only",
                    before["code_revision"],
                    after["code_revision"],
                    "--",
                    folder,
                ],
                text=True,
            ).splitlines()
            # These modules are used only to generate training examples, compute training
            # losses, and select checkpoints. None supplies the streaming inference path.
            if folder == "neural_decoder":
                allowed = {
                    "character_risk.py",
                    "continuous_training.py",
                    "hybrid_audio.py",
                    "select_continuous.py",
                    "select_risk.py",
                    "train_continuous.py",
                }
                if any(Path(path).name not in allowed for path in changed):
                    raise ValueError(
                        "Streaming code changed between acoustic selections"
                    )
            elif any(
                Path(path).name
                in {
                    "replay.py",
                    "continuous_turns.py",
                    "native_coverage.py",
                    "results.py",
                }
                for path in changed
            ):
                raise ValueError(
                    "Replay implementation changed between acoustic selections"
                )
        directory = actual if name != "archive" else actual / "archival-regression"
        scored = read(directory / (result + "-unpaced.json"))
        if scored["lock"] != digest(locks[1]):
            raise ValueError(
                "Results must retain the lock actually used for measurement"
            )
        rows[name] = dict(
            prior_lock=digest(locks[0]),
            measured_lock=scored["lock"],
            results=(directory / "results.json").as_posix(),
            edits=scored["all"]["edits"],
            characters=scored["all"]["characters"],
        )
    if set(reports) != {"confirmation", "replication", "20m"}:
        raise ValueError("Incomplete comparison")
    args.out.write_bytes(
        (
            json.dumps(
                dict(
                    checkpoint=package,
                    measurements=rows,
                    interpretation="Both studies selected the same receiver. "
                    "The timings and predictions were collected once under the listed measured locks.",
                ),
                indent=2,
            )
            + "\n"
        ).encode()
    )


if __name__ == "__main__":
    main()
