"""Measure one frozen receiver on each locked corpus and reuse completed ledgers."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "continuous-field"))
from replay import measured, summarize

from neural_decoder.rf_pairs import sha256

ROOT = Path("runs/field5/final")
MODEL = ROOT / "cwformer-field-greedy.pt"
CORPORA = {
    "confirmation": (
        "confirmation",
        "benchmarks/continuous-field/confirmation.json",
        "runs/continuous-field/originals",
    ),
    "replication": (
        "replication",
        "benchmarks/receiver-views/replication.json",
        "runs/receiver-views/replication/originals",
    ),
    "rf": (
        "rf",
        "benchmarks/local-carriers/rf-reference.json",
        "runs/local-carriers/rf-holdout/audio",
    ),
    "archive": ("archive", "benchmarks/greedy-field/archive.json", "runs/strict-field/sources"),
    "20m": ("published_20m", "benchmarks/greedy-risk/published-20m.json", "runs/field5/dec06"),
}


def run(*args):
    subprocess.run([sys.executable, *args], check=True)


def measure(name):
    stem, ref, audio = CORPORA[name]
    lock = ROOT / "frozen" / (stem + "-lock.json")
    record = json.loads(lock.read_bytes())
    if record["checkpoint"] != sha256(MODEL) or record["manifest"] != sha256(Path(ref)):
        raise ValueError("Frozen weights or reference changed")
    out = ROOT / "archival-regression" if name == "archive" else ROOT
    fast = out / (name + "-unpaced.json")
    if name == "rf":
        run(HERE.parent / "local-carriers/rf_benchmark.py", "--root", ROOT)
        return
    base = [
        "-m",
        "neural_decoder.field_replay",
        "--checkpoint",
        MODEL,
        "--lock",
        lock,
        "--manifest",
        ref,
        "--audio-root",
        audio,
    ]
    if not measured(fast, lock, False):
        run(*base, "--out", fast)
    if name == "20m":
        return
    live = out / (name + "-paced.json")
    if not measured(live, lock, True):
        run(*base, "--out", live, "--paced", "--compare", fast)
    (out / (name + "-summary.json")).write_text(
        json.dumps(summarize(out, name), indent=2) + "\n", encoding="utf8", newline="\n"
    )
    if name in ("confirmation", "replication"):
        conversations = name == "confirmation"
        prefix = "conversation-continuous" if conversations else "continuous"
        target = ROOT / (prefix + "-turns.json")
        if not target.exists():
            run(
                HERE.parent / "receiver-views/continuous_turns.py",
                "--root",
                ROOT,
                "--checkpoint",
                MODEL,
                *(["--conversations"] if conversations else []),
            )
        if json.loads(target.read_bytes())["summary"]["lock"] != sha256(lock):
            raise ValueError("Continuous replay belongs to a different receiver")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", choices=CORPORA)
    measure(p.parse_args().corpus)
