"""Lock native conversation references before predictions, then bind the selected receiver."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from neural_decoder.continuous_training import read
from neural_decoder.field_replay import native_end, symbols
from neural_decoder.rf_pairs import sha256


def write_once(path, value):
    encoded = (json.dumps(value, indent=2) + "\n").encode()
    if path.exists() and path.read_bytes() != encoded:
        raise ValueError(f"A different freeze exists at {path}")
    path.write_bytes(encoded)


def references(root):
    all_sources = read(HERE / "sources.json")
    refs = [HERE / "protocol.md", HERE / "sources.json", HERE / "discovery.json"]
    existing = [
        HERE.parent / "greedy-field/captures.json",
        HERE.parent / "receiver-views/replication-sources.json",
        HERE.parent / "receiver-views/contest-sources.json",
    ]
    known = " ".join(p.read_text(encoding="utf8") for p in existing)
    if (
        len(all_sources) != 24
        or len({r["date"] for r in all_sources}) != 24
        or len({r["sha256"] for r in all_sources}) != 24
        or any(r["sha256"] in known or r["id"] in known for r in all_sources)
    ):
        raise ValueError(
            "Conversation dates and original bytes must be distinct from earlier corpora"
        )
    summary = {}
    for split, count in (("train", 16), ("development", 2), ("confirmation", 6)):
        selected = [r for r in all_sources if r["split"] == split]
        ref_file = HERE / (split + ".json")
        reads = HERE / (split + "-reads.json.gz")
        refs.extend((ref_file, reads))
        turn_file = HERE / (split + "-whole-window-turns.json")
        if read(turn_file)["manifest"] != sha256(ref_file) or read(turn_file)["reads"] != sha256(
            reads
        ):
            raise ValueError("Full-window handoffs differ from the independent readings")
        refs.append(turn_file)
        manifest = read(ref_file)
        sources = {r["id"]: r for r in selected}
        if (
            len(sources) != count
            or set(sources) != {w["source"] for w in manifest["reviewed_windows"].values()}
            or manifest["reads_sha256"] != sha256(reads)
        ):
            raise ValueError(f"Missing independent reads or incorrect original dates for {split}")
        if manifest["reviewed_windows"] != read(root / split / "map.json"):
            raise ValueError("Review mapping changed")
        meta = {}
        for r in selected:
            loc = root / "originals"
            if (
                sha256(loc / r["downloaded_path"]) != r["sha256"]
                or sha256(loc / r["path"]) != r["playback_sha256"]
            ):
                raise ValueError("Changed original recording")
            meta[r["id"]] = sf.info(loc / r["path"])
        if {r["path"]: r["sha256"] for r in manifest["files"]} != {
            r["path"]: r["playback_sha256"] for r in selected
        }:
            raise ValueError("Manifest omits native audio")
        for case in manifest["cases"]:
            source = sources[case["source"]]
            if source["path"] != case["path"] or symbols(case["text"]) != [
                k["symbol"] for k in case["characters"]
            ]:
                raise ValueError("Literal transcript or native parent mismatch")
            native_end(case, meta[case["source"]])
        rows = manifest["cases"]
        summary[split] = dict(
            dates=[r["date"] for r in selected],
            windows=len(manifest["reviewed_windows"]),
            surveyed_seconds=sum(
                w["end"] - w["start"] for w in manifest["reviewed_windows"].values()
            ),
            cases=len(rows),
            verified_seconds=sum(r["end"] - r["start"] for r in rows),
            display_characters=sum(len(r["text"]) for r in rows),
            keyed_characters=sum(len(r["characters"]) for r in rows),
            complete_handoffs=sum(
                sum(i + 3 <= len(r["characters"]) for i in r["handoffs"]) for r in rows
            ),
        )
    return dict(
        files={p.name: sha256(p) for p in refs},
        prior_inventories={p.name: sha256(p) for p in existing},
        corpora=summary,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/continuous-field"))
    p.add_argument("--checkpoint", type=Path)
    study_mode = p.add_mutually_exclusive_group()
    study_mode.add_argument(
        "--risk-study",
        action="store_true",
        help="Bind the final character-risk development selection",
    )
    study_mode.add_argument(
        "--local-study",
        action="store_true",
        help="Bind the extra-carrier acoustic study and RF holdout",
    )
    study_mode.add_argument(
        "--field5-study",
        action="store_true",
        help="Bind the expanded survey study, earlier comparisons and RF holdout",
    )
    args = p.parse_args()
    root = args.root
    ref_lock = HERE / "reference-lock.json"
    verified = references(root)
    if not args.checkpoint:
        write_once(ref_lock, verified)
        print(json.dumps(verified["corpora"]), flush=True)
        return
    if read(ref_lock) != verified:
        raise ValueError("A previously locked reference changed")
    aux = HERE / "conditions-lock.json"
    if any(sha256(HERE / name) != digest for name, digest in read(aux)["files"].items()):
        raise ValueError("Received-mode annotations differ from their independent freeze")
    study_root = Path("runs/greedy-risk") if args.risk_study else root
    protocol = (
        HERE.parent / "greedy-risk/protocol.md" if args.risk_study else HERE / "protocol.md"
    )
    previous = root / "selection.json"
    if args.local_study:
        study_root = Path("runs/local-carriers")
        protocol = HERE.parent / "local-carriers/acoustic-study.md"
        previous = Path("runs/greedy-risk/selection.json")
    if args.field5_study:
        study_root = Path("runs/field5")
        protocol = HERE.parent / "field5/protocol.md"
        previous = Path("runs/local-carriers/selection.json")
    selection = study_root / "selection.json"
    study = read(selection)
    if args.field5_study:
        sys.path.insert(0, str(HERE.parent / "field5"))
        from verify_selection import verify_study

        training = verify_study(study, args.checkpoint)
    expected = (
        len(training["candidates"])
        if args.field5_study
        else (7 if args.risk_study or args.local_study else 12)
    )
    if (
        study["partial"]
        or len(study["candidates"]) != expected
        or study["protocol"] != sha256(protocol)
        or not study["previous_selection"]
        or "startup_development" not in study
    ):
        raise ValueError(
            "Complete all registered developmental comparisons and startup calibration"
        )
    if (args.risk_study or args.local_study or args.field5_study) and study[
        "previous_selection"
    ] != sha256(previous):
        raise ValueError("Earlier development selection changed before final freeze")
    received_lock = {}
    if args.risk_study or args.local_study or args.field5_study:
        sys.path.insert(0, str(HERE.parent / "greedy-risk"))
        from received_pool import reference

        pool = HERE.parent / "greedy-risk/received-pool.json"
        if reference() != read(pool):
            raise ValueError("Received-only pool differs from all eligible cases")
        received_lock["received_pool_sha256"] = sha256(pool)
    dest = study_root / "final/frozen"
    subprocess.run(
        [
            sys.executable,
            str(HERE.parent / "greedy-field/freeze.py"),
            "--checkpoint",
            str(args.checkpoint),
            "--selection",
            str(selection),
            "--out",
            str(dest),
        ],
        check=True,
    )
    base = read(dest / "archive-lock.json")
    if args.field5_study:
        write_once(dest / "training-lock.json", training)
    if args.local_study or args.field5_study:
        location = HERE.parent / "local-carriers"
        sys.path.insert(0, str(location))
        from rf_lock import verify

        locked = location / "rf-reference-lock.json"
        if verify() != read(locked):
            raise ValueError("RF references changed after independent freeze")
        write_once(
            dest / "rf-lock.json",
            dict(
                base,
                corpus="three-station-rf",
                reference_lock=sha256(locked),
                manifest=sha256(location / "rf-reference.json"),
            ),
        )
    for name, lock, manifest in (
        (
            "replication",
            HERE.parent / "receiver-views/reference-lock.json",
            HERE.parent / "receiver-views/replication.json",
        ),
        ("confirmation", ref_lock, HERE / "confirmation.json"),
    ):
        if read(lock)["files"][manifest.name] != sha256(manifest):
            raise ValueError("Field reference changed before scoring")
        write_once(
            dest / (name + "-lock.json"),
            dict(
                base,
                **received_lock,
                corpus=name,
                reference_lock=sha256(lock),
                manifest=sha256(manifest),
                condition_lock=sha256(aux) if name == "confirmation" else None,
                spacing_audit=(
                    sha256(HERE / "confirmation-spacing.json") if name == "confirmation" else None
                ),
                spacing_reads=(
                    sha256(HERE / "confirmation-spacing-reads.json.gz")
                    if name == "confirmation"
                    else None
                ),
            ),
        )


if __name__ == "__main__":
    main()
