"""Bind released field results to frozen choices, caches, logs and review evidence."""

import json
from pathlib import Path

from neural_decoder.rf_pairs import sha256

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def require(value, message):
    if not value:
        raise ValueError(message)


def include_training(files, root, selected, model):
    """Check inputs against the existing lock without changing a score or choosing a model."""
    final = root / "final"
    frozen = final / "frozen"
    lock = read(frozen / "training-lock.json")
    require(
        lock["checkpoint"] == sha256(model) and lock["winner"] == selected["neural"]["sha256"],
        "Deployment differs from the training lock",
    )
    candidates = lock["candidates"]
    require(
        len(candidates) == len(selected["candidates"]) and len(candidates) > 7,
        "Incomplete candidates",
    )
    for c, r in zip(candidates, selected["candidates"], strict=True):
        code = c["sha256"]
        require(
            code == r["sha256"] and c["path"] == r["path"], "Wrong order of candidate weights"
        )
        require(
            set(c["predictions"]) == set(r["predictions"]) == set(r["development"]),
            "Development groups changed",
        )
        for name, digest in c["predictions"].items():
            key = r["predictions"][name]
            require(Path(key).name == key, "Invalid prediction path")
            p = root / "development" / code / key
            require(sha256(p) == digest, "Changed cached predictions")
            saved = read(p)
            require(
                saved["checkpoint"] == code and saved["features"] + ".json" == key,
                "Prediction identity mismatch",
            )
            files.append(p)
    for name, t in lock["trials"].items():
        folder = root / "trials" / name
        require(folder.as_posix() == t["args"]["out"], "Trial has the wrong folder")
        require((folder / "log.txt").is_file(), "No training log")
        files.extend(sorted(folder.glob("log*.txt")))
        for n, stats in t["steps"].items():
            require(stats["training_usage"]["updates"] == int(n), "Incorrect exposure count")
        require(str(t["args"]["steps"]) in t["steps"], "Incomplete training")
        for path, digest in t["args"]["reference_sha256"].items():
            p = Path(path)
            require(not p.is_absolute() and ".." not in p.parts, "Nonportable study input")
            if p.parts[0] == "benchmarks" and p.suffix in (".json", ".md"):
                require(sha256(p) == digest, "Changed study reference")
                files.append(p)
    files.extend([HERE / "matrix.json", HERE / "matrix.md", HERE / "keying_matrix.py"])
    for name in ("handoffs-deployment.json", "handoffs-recorded.json"):
        files.append(final / name)
    extra = read(final / "rescued.json")
    require(
        extra["script"] == sha256(HERE / "rescued.py")
        and extra["registered"] == sha256(HERE / "rescued.md")
        and extra["field5"] == lock["checkpoint"]
        and extra["v4"] == sha256(Path("runs/greedy-risk/final/cwformer-field-greedy.pt"))
        and extra["training_lock"] == sha256(frozen / "training-lock.json")
        and len({r["id"] for r in extra["clips"]}) == len(extra["clips"]) == 592,
        "Incomplete extra 20 m comparison",
    )
    files.extend((final / "rescued.json", HERE / "rescued.md", HERE / "rescued.py"))
    return lock["trials"]


def verify_replays(final, model):
    """Check every recording set and paired replay including its exact reference lock."""
    locks = final / "frozen"
    for prefix, kind in (
        ("confirmation", "confirmation"),
        ("replication", "replication"),
        ("20m", "published_20m"),
        ("rf", "rf"),
        ("archive", "archive"),
    ):
        folder = final / "archival-regression" if prefix == "archive" else final
        seal = locks / (kind + "-lock.json")
        require(read(seal)["checkpoint"] == sha256(model), "Wrong package for " + prefix)
        copies = []
        for mode in ("unpaced",) if prefix == "20m" else ("unpaced", "paced"):
            p = folder / (prefix + "-" + mode + ".json")
            info = read(p)
            require(
                info["lock"] == sha256(seal) and info["paced"] == (mode == "paced"),
                "Mismatched " + prefix + " replay",
            )
            with p.with_suffix(".jsonl").open(encoding="utf8") as f:
                rows = [(r["id"], r["observed"]) for r in map(json.loads, f)]
            require(
                len(rows) == len(dict(rows)) == info["all"]["cases"] > 0,
                "Incomplete per-case evidence",
            )
            if copies:
                require(
                    info["same_copy_as_unpaced"] and dict(rows) == dict(copies),
                    "Pacing changes text",
                )
            copies = rows


def include_matrix(files, final, model, baseline):
    """Check the two complete challenge replays against the registered manifest."""
    manifest = read(HERE / "matrix.json")
    expected = [row["pcm"] for row in manifest["cases"]]
    require(len(expected) == manifest["count"], "Incorrect challenge size")
    for name, checkpoint in (("v4", baseline), ("field5", model)):
        path = final / ("matrix-" + name + ".json")
        study = read(path)
        require(
            study["checkpoint"] == sha256(checkpoint)
            and study["script"] == sha256(HERE / "keying_matrix.py")
            and study["challenge"] == sha256(HERE / "matrix.json")
            and [row["pcm"] for row in study["predictions"]] == expected,
            "Incomplete or changed synthetic challenge",
        )
        files.append(path)
