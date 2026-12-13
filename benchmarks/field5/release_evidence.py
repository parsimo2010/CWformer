"""Package the cutoff study from committed settings and existing prediction ledgers."""

import hashlib
import zipfile
from pathlib import Path

from artifacts import read, require, verify_replays

from neural_decoder.rf_pairs import sha256

ROOT = Path("runs/field5")
FINAL = ROOT / "final"
MODEL = FINAL / "cwformer-field-greedy.pt"
BENCH = Path("benchmarks/field5")
V4 = Path("runs/greedy-risk/final")
OUT = FINAL / "cwformer-v5-evidence.zip"


def files():
    lock = read(FINAL / "frozen/training-lock.json")
    code = sha256(MODEL)
    study = read(ROOT / "selection.json")
    verify_replays(FINAL, MODEL)
    require(
        code == lock["checkpoint"] == read(FINAL / "received-results.json")["checkpoint"],
        "Model changed",
    )
    require(study["neural"]["sha256"] == lock["winner"], "Wrong development choice")
    for path in [ROOT / "selection.json", *sorted((FINAL / "frozen").glob("*.json"))]:
        require(
            sha256(path) == sha256(BENCH / "workstation" / path.name), "Published lock mismatch"
        )
        yield path
    for row, candidate in zip(study["candidates"], lock["candidates"], strict=True):
        require(row["sha256"] == candidate["sha256"], "Wrong scoring cache")
        require(
            len(row["predictions"]) == len(candidate["predictions"]) == 12, "Incomplete cache"
        )
        for name, expected in candidate["predictions"].items():
            path = ROOT / "development" / candidate["sha256"] / row["predictions"][name]
            require(sha256(path) == expected, "Changed predictions")
            yield path
    for label in lock["trials"]:
        yield from sorted((ROOT / "trials" / label).glob("log*.txt"))
    for name in [
        "protocol.md",
        "final-comparison.csv",
        "final-comparison.md",
        "test-edges.json",
        "verified-edges.json",
        "scoring.md",
        "receiver_results.py",
        "receiver_compare.py",
        "release_replay.py",
        "holdout_receivers.py",
        "timing_report.py",
    ]:
        yield BENCH / name
    yield Path("neural_decoder/verified_cw.py")
    for name in ["handoffs-recorded.json", "handoffs-deployment.json"]:
        r = read(FINAL / name)
        require(
            r["checkpoint_sha256"] == code and r["threads"] == 2 and r["chunk_ms"] == 120,
            "Wrong switch test",
        )
    for folder in (FINAL, FINAL / "archival-regression"):
        for ext in ("json", "jsonl", "csv", "md"):
            yield from sorted(folder.glob("*." + ext))
    groups = read(FINAL / "receiver-results.json")["reports"]
    require([len(r["groups"]) for r in groups] == [12, 6], "Incomplete table")
    for name in ["confirmation", "replication", "archive", "20m"]:
        folder = V4 / "archival-regression" if name == "archive" else V4
        for extension in ["json", "jsonl"]:
            yield folder / (name + "-unpaced." + extension)
        yield V4 / "frozen" / (("published_20m" if name == "20m" else name) + "-lock.json")
    for report in groups:
        for name, result in report["groups"].items():
            for key, item in result["inputs"].items():
                if item["origin"] == "incremental":
                    p = ROOT / "receivers" / key / (name + ".json")
                    require(sha256(p) == item["observed_sha256"], "Wrong incremental copy")
                    yield p
    for path in [
        "greedy-risk/received-pool.json",
        "greedy-risk/published-20m.json",
        "greedy-field/archive.json",
        "receiver-views/replication.json",
        "continuous-field/confirmation.json",
        "continuous-field/confirmation-conditions.json",
        "local-carriers/rf-reference.json",
    ]:
        yield Path("benchmarks") / path


def package():
    manifest = {}
    with zipfile.ZipFile(
        OUT.with_suffix(".partial"), "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4
    ) as archive:
        for path in sorted(set(files())):
            name = path.as_posix()
            require(
                path.is_file() and not path.is_absolute() and ".." not in path.parts,
                "Missing or invalid file " + name,
            )
            raw = path.read_bytes()
            manifest[name] = hashlib.sha256(raw).hexdigest()
            archive.writestr(name, raw)
        archive.writestr(
            "SHA256SUMS", "".join(f"{digest}  {name}\n" for name, digest in manifest.items())
        )
    with zipfile.ZipFile(OUT.with_suffix(".partial")) as z:
        require(len(z.namelist()) == len(manifest) + 1, "Unexpected member count")
        for name, digest in manifest.items():
            require(hashlib.sha256(z.read(name)).hexdigest() == digest, "Wrong archived file")
    OUT.with_suffix(".partial").replace(OUT)
    print(len(manifest), OUT.stat().st_size, sha256(OUT))


if __name__ == "__main__":
    package()
