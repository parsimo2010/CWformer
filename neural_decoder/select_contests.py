"""Compare the 23-candidate incumbent with two matched cross-station continuations."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch
from neural_decoder.checkpoint_io import load_checkpoint

from neural_decoder.field_challenge import load_challenge
from neural_decoder.field_data import catalog
from neural_decoder.field_eval import batch, score
from neural_decoder.greedy_receiver import acoustic_model
from neural_decoder.rf_pairs import sha256
from neural_decoder.select_receiver import BENCH, ROOT, local_score

ARMS = ("contest-control", "contest-reception")


def read(path):
    return json.loads(path.read_bytes())


def development(base):
    location = Path("data/morsedecode-cw/corpus.json")
    clips, meta = catalog(location)
    sets = {"natural": (location, [c for c in clips if c.split == "valid"], None)}
    for name, path in (
        ("stress", Path("runs/v3-challenge-valid/cases.json")),
        ("rf", ROOT / "diagnostic/cases.json"),
    ):
        cases, _ = load_challenge(path, meta["sha256"], "valid")
        sets[name] = path, cases, None
    for name, path, audio in (
        (
            "dec5",
            BENCH / "local-development.json",
            Path("runs/strict-field/rf-dev/blind"),
        ),
        ("new-20m", BENCH / "new-20m-valid.json", Path("runs/new-20m/valid/audio")),
        ("new-40m", BENCH / "new-40m-valid.json", Path("runs/new-40m/valid/audio")),
        ("club", ROOT / "contests/valid.json", ROOT / "contests/originals"),
    ):
        data = read(path)
        for f in data["files"]:
            if sha256(audio / f["path"]) != f["sha256"]:
                raise ValueError(f"Development input changed for {name}")
        sets[name] = path, data, audio
    expected = {
        r["id"]: r["sha256"]
        for r in read(BENCH / "contest-sources.json")
        if r["split"] == "valid"
    }
    if sets["club"][1]["sources"] != expected or {
        c["source"] for c in sets["club"][1]["cases"]
    } != set(expected):
        raise ValueError("Unexpected original event in club development")
    if base["inputs"] != {k: sha256(p) for k, (p, _, _) in sets.items() if k != "club"}:
        raise ValueError("Previous and current development inputs differ")
    return sets


def score_candidate(path, sets, base, prior=None):
    digest = sha256(path)
    scores = {} if prior is None else dict(prior["development"])
    params = None if prior is None else prior["params"]
    model = None
    for name, (manifest, material, audio) in sets.items():
        if name in scores:
            continue
        key = "|".join(
            (
                base["selection_code"],
                sha256(Path(__file__)),
                digest,
                sha256(manifest),
                name,
                str(torch.__version__),
            )
        )
        target = (
            ROOT
            / "development-scores"
            / (hashlib.sha256(key.encode()).hexdigest() + ".json")
        )
        if target.exists():
            result = read(target)
        else:
            if model is None:
                model = acoustic_model(path)
            if audio is None:
                predictions = batch(manifest, material, model, 1)
                result = dict(
                    score(material, predictions)["all"], predictions=predictions
                )
            else:
                result = local_score(material, audio, model)
            result["params"] = sum(p.numel() for p in model.parameters())
            tmp = target.with_suffix(".partial")
            tmp.write_bytes(json.dumps(result, separators=(",", ":")).encode())
            tmp.replace(target)
        scores[name] = {
            k: v for k, v in result.items() if k not in ("predictions", "params")
        }
        scores[name]["cache"] = target.name
        params = result["params"]
    if digest != sha256(path) or (prior is not None and prior["sha256"] != digest):
        raise ValueError("Candidate changed during selection")
    local = sum(scores[k]["cer"] for k in ("dec5", "new-20m", "new-40m")) / 3
    old = (
        0.5 * scores["natural"]["cer"]
        + 0.2 * scores["stress"]["cer"]
        + 0.15 * local
        + 0.15 * scores["rf"]["cer"]
    )
    return dict(
        path=path.as_posix(),
        sha256=digest,
        mode="greedy",
        value=1,
        params=params,
        development=scores,
        objective=old,
        cross_station_objective=0.8 * old + 0.2 * scores["club"]["cer"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=ROOT / "selection-base.json")
    p.add_argument("--out", type=Path, default=ROOT / "selection.json")
    args = p.parse_args()
    base = read(args.base)
    if base["partial"] or len(base["candidates"]) != 23:
        raise ValueError("Expected complete original development selection")
    sets = development(base)
    prior = base["neural"]
    finalists = [score_candidate(Path(prior["path"]), sets, base, prior)]
    for arm in ARMS:
        folder = ROOT / "trials" / arm
        last = folder / "last.pt"
        if load_checkpoint(last, mmap=True, map_location="meta")["step"] != 3600:
            raise ValueError(f"Incomplete training for {arm}")
        ema = folder / "final-ema.pt"
        if not ema.exists() or ema.stat().st_mtime_ns < last.stat().st_mtime_ns:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "neural_decoder.average_field",
                    str(ema),
                    str(last),
                    "--ema",
                ],
                check=True,
            )
        for filename in (folder / "best.pt", ema):
            row = score_candidate(filename, sets, base)
            finalists.append(row)
            print(
                filename,
                row["objective"],
                row["development"]["club"]["cer"],
                flush=True,
            )
    winner = min(
        finalists,
        key=lambda r: (
            r["cross_station_objective"],
            r["objective"],
            r["development"]["natural"]["cer"],
            r["params"],
        ),
    )
    all_rows = [
        finalists[0] if row["path"] == prior["path"] else row
        for row in base["candidates"]
    ] + finalists[1:]
    value = dict(
        base,
        inputs={k: sha256(v[0]) for k, v in sets.items()},
        candidates=all_rows,
        neural=winner,
        original_selection=sha256(args.base),
        winner_before_contests=prior,
        contest_finalists=[r["path"] for r in finalists],
        contest_protocol=sha256(BENCH / "contest-study.md"),
    )
    args.out.write_bytes((json.dumps(value, indent=2) + "\n").encode())
    print(
        "Development winner",
        winner["path"],
        winner["cross_station_objective"],
        flush=True,
    )


if __name__ == "__main__":
    main()
