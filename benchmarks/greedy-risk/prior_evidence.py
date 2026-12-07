"""Verify and bundle the two preceding studies' field predictions and training traces."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from check_evidence import check, score


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inspect(evidence, checkpoint, prefix, corpora):
    weights = digest(checkpoint)
    with zipfile.ZipFile(evidence) as bundle:
        if failed := bundle.testzip():
            raise ValueError("Corrupt evidence member: " + failed)
        sums = json.loads(bundle.read("sha256.json"))
        if sums.pop(prefix + checkpoint.name) != weights:
            raise ValueError("Comparison checkpoint differs from the measured receiver")
        names = set(bundle.namelist())
        # The first evidence exporter recorded its training summary outside the
        # internal hash ledger. Its bytes are covered by the complete archive digest.
        expected = set(sums) | {"sha256.json"}
        if not prefix:
            expected.add("training.json")
        if names != expected or len(names) != len(bundle.infolist()):
            raise ValueError("The comparison archive's members differ")
        for name, wanted in sums.items():
            with bundle.open(name) as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != wanted:
                    raise ValueError("Comparison checksum differs: " + name)
        results = {}
        for corpus in corpora:
            stem = prefix + corpus
            fast = json.loads(bundle.read(stem + "-unpaced.json"))
            live = json.loads(bundle.read(stem + "-paced.json"))
            if fast["lock"] != live["lock"] or not live["same_copy_as_unpaced"]:
                raise ValueError("Comparison receiver differs between replay modes")
            rows = list(map(json.loads, bundle.read(stem + "-unpaced.jsonl").splitlines()))
            paced = map(json.loads, bundle.read(stem + "-paced.jsonl").splitlines())
            for row, other in zip(rows, paced, strict=True):
                fields = ("id", "expected", "observed", "input_frames")
                if any(row[k] != other[k] for k in fields):
                    raise ValueError("Pacing changed the input or delivered copy")
            measured = score(rows)
            check(fast["all"], measured)
            results[corpus] = dict(unpaced=measured, paced=live["all"])
    return dict(
        checkpoint=weights, archive_sha256=digest(evidence),
        verified_member_hashes=len(sums), results=results,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--receipt", type=Path, required=True)
    args = p.parse_args()
    first = Path("runs/strict-field")
    second = Path("runs/receiver-views/final")
    sources = {
        "first-study.zip": (first / "greedy-incumbent-evidence.zip", first, "", ("archive", "20m")),
        "receiver-study.zip": (second / "greedy-field-evidence.zip", second,
                               second.as_posix() + "/", ("replication", "archive", "20m")),
    }
    verified = {}
    for name, (evidence, folder, prefix, corpora) in sources.items():
        verified[name] = inspect(evidence, folder / "cwformer-field-greedy.pt", prefix, corpora)
    tmp = args.out.with_suffix(".partial")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, (evidence, *_) in sources.items():
            archive.write(evidence, name)
        archive.writestr("verified-results.json", json.dumps(verified, indent=2) + "\n")
    with zipfile.ZipFile(tmp) as archive:
        if archive.testzip():
            raise ValueError("Invalid combined comparison evidence")
    tmp.replace(args.out)
    receipt = dict(archive=args.out.name, sha256=digest(args.out), bytes=args.out.stat().st_size,
                   studies=verified)
    args.receipt.write_bytes((json.dumps(receipt, indent=2) + "\n").encode())
    print(args.out, receipt["sha256"], receipt["bytes"])


if __name__ == "__main__":
    main()
