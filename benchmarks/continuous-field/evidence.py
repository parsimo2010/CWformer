"""Bundle the final per-character outcomes, measured single-network configuration and training audit."""

import argparse
import importlib.util
import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from neural_decoder.checkpoint_io import load_checkpoint
from neural_decoder.rf_pairs import sha256

# Both evidence commands are standalone entry points outside the Python package.
spec = importlib.util.spec_from_file_location(
    "receiver_evidence", HERE.parent / "receiver-views/evidence.py"
)
receiver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(receiver)
read = receiver.read
from conditions import overlay
from native_coverage import continuous_coverage
from spacing_audit import sensitivity


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/continuous-field"))
    p.add_argument("--out", type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--risk-study",
        action="store_true",
        help="Verify the final character-risk study",
    )
    mode.add_argument(
        "--local-study",
        action="store_true",
        help="Verify the expanded real-carrier, splicing and bounded-attention comparison",
    )
    mode.add_argument(
        "--field5-study", action="store_true", help="Check the frozen recording study"
    )
    args = p.parse_args()
    root = args.root
    final = root / "final"
    selected = read(root / "selection.json")
    model = final / "cwformer-field-greedy.pt"
    result = read(final / "results.json")
    if (
        selected["partial"]
        or (
            not args.field5_study
            and len(selected["candidates"]) != (7 if args.risk_study or args.local_study else 12)
        )
        or set(result) != {"confirmation", "replication", "20m"}
    ):
        raise ValueError("Incomplete continuous study")
    snapshots = {r["path"]: r for r in selected["candidates"]}
    training = {}
    files = [
        root / "selection.json",
        final / "results.json",
        final / "handoffs.json",
        HERE / "reference-lock.json",
    ]
    files.extend(sorted((final / "frozen").glob("*-lock.json")))
    if args.risk_study or args.local_study or args.field5_study:
        sys.path.insert(0, str(HERE.parent / "greedy-risk"))
        from received_pool import measure, reference

        pooled = final / "received-results.json"
        pooled.write_bytes((json.dumps(measure(final, reference()), indent=2) + "\n").encode())
        files.extend(
            (
                pooled,
                HERE.parent / "greedy-risk/received-pool.json",
                final / "received-misses.csv",
                final / "received-eof-only.csv",
            )
        )
        archive = final / "archival-regression"
        if read(archive / "archive-paced.json")["lock"] != sha256(
            final / "frozen/archive-lock.json"
        ):
            raise ValueError("Archival regression used a different acoustic package")
        files.extend(
            archive / name
            for name in (
                "archive-unpaced.json",
                "archive-unpaced.jsonl",
                "archive-paced.json",
                "archive-paced.jsonl",
                "archive-misses.csv",
                "archive-eof-only.csv",
                "results.json",
            )
        )
        files.extend(
            HERE.parent / "greedy-risk" / name
            for name in (
                "training-gaps.json",
                "training-spacing-reads.json.gz",
                "protocol.md",
            )
        )
    arms = (
        ("mixed", "spacing", "risk") if args.risk_study else ("crop", "context", "context-marks")
    )
    steps = (1500, 4500) if args.risk_study else (1500, 3000, 4500)
    if args.local_study or args.field5_study:
        arms, steps = ("expanded", "spliced", "future"), (3000, 6000)
        local = HERE.parent / "local-carriers"
        rf_lock = read(final / "frozen/rf-lock.json")
        if (
            rf_lock["checkpoint"] != sha256(model)
            or rf_lock["reference_lock"] != sha256(local / "rf-reference-lock.json")
            or rf_lock["manifest"] != sha256(local / "rf-reference.json")
            or read(final / "rf-paced.json")["lock"] != sha256(final / "frozen/rf-lock.json")
        ):
            raise ValueError("RF receiver, references or paced replay changed")
        files.extend(
            local / name
            for name in (
                "acoustic-study.md",
                "rf-protocol.md",
                "rf-reference-lock.json",
                "rf-reference.json",
                "rf-reads.json.gz",
                "new-20m-train.json",
                "new-40m-train.json",
                "splice-audit.json",
            )
        )
        files.extend(
            final / name
            for name in (
                "rf-results.json",
                "rf-unpaced.json",
                "rf-unpaced.jsonl",
                "rf-unpaced.txt",
                "rf-paced.json",
                "rf-paced.jsonl",
                "rf-paced.txt",
                "rf-eof-only.csv",
                "rf-misses.csv",
                "rf-continuous-turns.json",
                "rf-continuous-unpaced.txt",
                "rf-continuous-paced.txt",
                "rf-uninterrupted-coverage.json",
            )
        )
    if args.field5_study:
        sys.path.insert(0, str(HERE.parent / "field5"))
        from artifacts import include_matrix, include_training, verify_replays

        training = include_training(files, root, selected, model)
        verify_replays(final, model)
        include_matrix(
            files, final, model, Path("runs/greedy-risk/final/cwformer-field-greedy.pt")
        )
        arms = ()
        import subprocess

        comparison = final / "received-comparison.json"
        subprocess.run(
            [
                sys.executable,
                str(HERE.parent / "greedy-risk/received_comparison.py"),
                "--root",
                str(final),
                "--out",
                str(comparison),
            ],
            check=True,
        )
        files.append(comparison)
    for arm in arms:
        folder = root / "trials" / arm
        files.append(folder / "log.txt")
        curve = []
        for step in steps:
            p = folder / f"ema-{step}.pt"
            st = load_checkpoint(p, mmap=True, map_location="meta")
            if (
                st["step"] != step
                or st["args"]["arm"] != arm
                or sha256(p) != snapshots[p.as_posix()]["sha256"]
            ):
                raise ValueError("Trained network differs from the registered development table")
            curve.append(
                dict(
                    step=step,
                    source_usage=st["validation"]["training_usage"],
                    sha256=sha256(p),
                    prior=st["args"]["parent_sha256"],
                    reference_checksums=st["args"]["reference_sha256"],
                )
            )
        training[arm] = curve
    details = {}
    if args.local_study or args.field5_study:
        rf = HERE.parent / "local-carriers/rf-reference.json"
        details["rf"] = dict(
            keyed=receiver.audit_stations(rf, final / "rf-paced.jsonl"),
            passages=receiver.complete_turns(rf, final, "rf"),
            per_session=read(final / "rf-paced.json")["slices"],
        )
    for stem in ("confirmation", "replication"):
        ref = (
            HERE / "confirmation.json"
            if stem == "confirmation"
            else HERE.parent / "receiver-views/replication.json"
        )
        which = read(final / "frozen" / (stem + "-lock.json"))
        if (
            which["manifest"] != sha256(ref)
            or which["checkpoint"] != sha256(model)
            or which["selection"] != sha256(root / "selection.json")
        ):
            raise ValueError("Final package, selection or reference differs")
        for mode in ("unpaced", "paced"):
            files.extend(
                final / (stem + "-" + mode + suffix) for suffix in (".json", ".jsonl", ".txt")
            )
        files.extend(final / (stem + s) for s in ("-eof-only.csv", "-misses.csv"))
        name = "conversation-continuous" if stem == "confirmation" else "continuous"
        files.extend(final / (name + s) for s in ("-turns.json", "-unpaced.txt", "-paced.txt"))
        c = final / (
            "conversation-released-comparison"
            if stem == "confirmation"
            else "released-comparison"
        )
        files.extend(
            c / f
            for f in (
                "comparison.json",
                "selection.json",
                stem + "-lock.json",
                stem + "-unpaced.json",
                stem + "-unpaced.jsonl",
            )
        )
        evaluated = ref
        if stem == "confirmation":
            aux = HERE / "conditions-lock.json"
            if sha256(aux) != which["condition_lock"] or any(
                sha256(HERE / name) != digest for name, digest in read(aux)["files"].items()
            ):
                raise ValueError("Received-mode reference changed after freeze")
            evaluated = final / "confirmation-station-reference.json"
            evaluated.write_bytes(
                (
                    json.dumps(
                        overlay(ref, read(HERE / "confirmation-conditions.json")),
                        separators=(",", ":"),
                    )
                    + "\n"
                ).encode()
            )
            files.extend((evaluated, aux))
        details[stem] = dict(
            keyed=receiver.audit_stations(evaluated, final / (stem + "-paced.jsonl")),
            passages=receiver.complete_turns(evaluated, final, stem),
            per_session=read(final / (stem + "-paced.json"))["slices"],
        )
        if stem == "confirmation":
            gap_audit = HERE / "confirmation-spacing.json"
            gap_reads = HERE / "confirmation-spacing-reads.json.gz"
            if which["spacing_audit"] != sha256(gap_audit) or which["spacing_reads"] != sha256(
                gap_reads
            ):
                raise ValueError("Gap observations changed after freeze")
            with (final / "confirmation-unpaced.jsonl").open(encoding="utf8") as f:
                outputs = {r["id"]: r["observed"] for r in map(json.loads, f)}
            gap_result = sensitivity(read(ref), read(gap_audit), outputs)
            if gap_result["official_edits"] != result[stem]["unpaced"]["edits"]:
                raise ValueError(
                    "Spacing sensitivity disagrees with official fixed-reference edits"
                )
            details[stem]["spacing_sensitivity"] = gap_result
            files.extend([gap_audit, gap_reads])
        coverage = continuous_coverage(read(ref), read(final / (name + "-turns.json")))
        coverage_file = final / (stem + "-continuous-coverage.json")
        coverage_file.write_bytes((json.dumps(coverage, indent=2) + "\n").encode())
        files.append(coverage_file)
        details[stem]["continuous_time_and_symbol_matches"] = {
            k: v for k, v in coverage.items() if k != "keys"
        }
    files.extend(final / ("20m-unpaced" + suffix) for suffix in (".json", ".jsonl", ".txt"))
    details["historical"] = receiver.historical_comparison(
        Path("runs/strict-field/published-baseline/20m-published-convention.jsonl"),
        final / "20m-unpaced.jsonl",
    )
    files.extend(
        (
            HERE.parent / "receiver-views/workstation/historical-reference-audit.json",
            Path("runs/strict-field/historical-edge-audit/audit.json.gz"),
        )
    )
    (final / "station-results.json").write_bytes((json.dumps(details, indent=2) + "\n").encode())
    (final / "training-results.json").write_bytes(
        (json.dumps(training, indent=2) + "\n").encode()
    )
    files.extend((final / "station-results.json", final / "training-results.json"))
    # Include prediction caches actually used by development ranking for each new network.
    cache = Path("runs/receiver-views/development-scores")
    if not args.field5_study:
        files.extend(
            {
                cache / cohort["cache"]
                for r in selected["candidates"]
                for cohort in r["development"].values()
            }
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".partial")
    # Reference manifests are located relative to this script, while run outputs
    # are located relative to the checkout. Use repository-relative ZIP names
    # for both so the digest ledger also works on a different host.
    checkout = HERE.parents[1]
    members = {(p.relative_to(checkout) if p.is_absolute() else p).as_posix(): p for p in files}
    checks = {name: sha256(members[name]) for name in sorted(members)}
    checks[model.as_posix()] = sha256(model)
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=7) as z:
        for name, path in sorted(members.items()):
            z.write(path, name)
        z.writestr("sha256.json", json.dumps(checks, indent=2))
    with zipfile.ZipFile(tmp) as z:
        if error := z.testzip():
            raise ValueError(f"Incomplete evidence archive: {error}")
    tmp.replace(args.out)
    print(args.out, sha256(args.out), len(checks), flush=True)


if __name__ == "__main__":
    main()
