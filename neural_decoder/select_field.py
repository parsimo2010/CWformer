"""Validation selection and frozen test evaluation for field and two-decoder fusion."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from neural_decoder.field_data import catalog, read_clip
from neural_decoder.field_eval import batched_scores, score, transcribe
from neural_decoder.fusion import alternatives, fuse, carrier_quality
from neural_decoder.train_field import load_model


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def select_winners(report):
    rows = report["results"]

    def settings(row):
        return (row["sha256"], row["mode"], row["value"], row.get("focus_mix", 0.0), row.get("prior_sha256"))

    challenge = {settings(r): r["scores"]["all"]["cer"] for r in rows if r["split"] == "challenge"}

    def criterion(row):
        key = settings(row)
        real = row["scores"]["all"]["cer"]
        return (0.7 * real + 0.3 * challenge[key] if challenge else real, row["value"])

    for key in ("neural", "ensemble"):
        candidates = [
            r
            for r in rows
            if r["split"] == "valid" and (r["mode"] in ("adaptive", "fusion")) == (key == "ensemble")
        ]
        if key == "ensemble":
            candidates = [r for r in candidates if r["sha256"] == report["neural"]["sha256"]]
        if candidates:
            report[key] = min(candidates, key=criterion)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--select", nargs="+", type=Path, metavar="CHECKPOINT")
    action.add_argument("--merge", nargs="+", type=Path, help="Select across completed validation grids")
    action.add_argument("--evaluate", type=Path, metavar="SELECTION_JSON")
    p.add_argument("--catalog", type=Path, required=True)
    p.add_argument("--classical", type=Path, help="MorseDecode JSONL for optional fusion or comparison")
    p.add_argument("--neural-only", action="store_true", help="Evaluate the acoustic network independently")
    p.add_argument("--text-prior", type=Path, help="Optional train-only neural character prior")
    p.add_argument(
        "--focus-mix", type=float, default=0.0, help="Log-probability weight of the tracked second view"
    )
    p.add_argument("--challenge", type=Path, help="Generated cases.json for the corresponding split")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--predictions", type=Path, help="Write per-clip transcripts for the frozen evaluation")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    if not 0 <= args.focus_mix <= 1:
        p.error("Focus mix must be between 0 and 1")
    torch.set_num_threads(args.threads)
    catalog_clips, meta = catalog(args.catalog)
    if not args.classical and not args.neural_only:
        p.error("Choose --neural-only or supply --classical predictions")
    classic = (
        {
            r["id"]: r["text"]
            for r in map(json.loads, args.classical.read_text(encoding="utf-8-sig").splitlines())
        }
        if args.classical
        else {}
    )
    report = {
        "catalog": meta["sha256"],
        "classical_sha256": digest(args.classical) if args.classical else None,
        "results": [],
    }
    if args.merge:
        for path in args.merge:
            other = json.loads(path.read_bytes())
            if any(other[k] != report[k] for k in ("catalog", "classical_sha256")) or any(
                row["split"] not in ("valid", "challenge") for row in other["results"]
            ):
                raise ValueError("Merge matching validation reports only")
            if report.get("classical") != other.get("classical") and "classical" in report:
                raise ValueError("Validation challenges differ")
            if "challenge_fingerprint" in other:
                if (
                    report.get("challenge_fingerprint", other["challenge_fingerprint"])
                    != other["challenge_fingerprint"]
                ):
                    raise ValueError("Validation challenge PCM or references differ")
                report["challenge_fingerprint"] = other["challenge_fingerprint"]
            if "classical" in other:
                report["classical"] = other["classical"]
            report["results"].extend(other["results"])
        select_winners(report)
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
        return
    selection = {}
    if args.evaluate:
        selection = json.loads(args.evaluate.read_text(encoding="utf8"))
        for field in ("catalog", "classical_sha256") if args.classical else ("catalog",):
            if selection[field] != report[field]:
                raise ValueError(f"Selection {field} differs")
        selected_keys = ["neural"] if args.neural_only else ["neural", "ensemble"]
        models = {Path(selection[key]["path"]) for key in selected_keys}
    else:
        models = args.select
    splits = ["valid"] if args.select else ["test", "original_holdout"]
    if args.challenge:
        from neural_decoder.field_challenge import load_challenge

        challenge, rival = load_challenge(args.challenge, meta["sha256"], splits[0])
        identity = sorted((c.id, c.sha, c.text) for c in challenge)
        report["challenge_fingerprint"] = hashlib.sha256(json.dumps(identity).encode("utf8")).hexdigest()
        if not args.neural_only and len(rival) != len(challenge):
            raise ValueError("Fusion requires a challenge rendered with --include-classical")
        classic.update(rival)
        splits.append("challenge")
    from neural_decoder.text_prior import load_prior

    prior_path = args.text_prior
    if args.evaluate and selection["neural"]["mode"] == "lm":
        prior_path = Path(selection["neural"]["text_prior"])
        if digest(prior_path) != selection["neural"]["prior_sha256"]:
            raise ValueError("Selected text prior changed")
    prior = load_prior(prior_path) if prior_path else None
    quality = {}
    for path in sorted(models):
        checkpoint_hash = digest(path)
        model = load_model(path, torch.device("cpu"))
        mixes = (
            [args.focus_mix]
            if args.select
            else sorted(
                {
                    selection[k].get("focus_mix", 0.0)
                    for k in selected_keys
                    if Path(selection[k]["path"]) == path
                }
            )
        )
        for split, focus_mix in ((s, m) for s in splits for m in mixes):
            clips = [c for c in catalog_clips if c.split == split]
            source = args.catalog
            if split == "challenge":
                source, clips = args.challenge, challenge
            grid = [("greedy", 1), ("beam", 5)] + [("fusion", t) for t in (1, 3, 5, 7, 9, 12, 16, 20, 28, 40)]
            grid.extend(("adaptive", t) for t in (3, 5, 7, 9, 12))
            if args.neural_only:
                grid = [("greedy", 1), ("beam", 5)]
            if prior and not focus_mix:
                grid.extend(("lm", alpha) for alpha in (0.15, 0.35, 0.65, 1.0, 1.35))
            if args.evaluate:
                choices = [
                    selection[key]
                    for key in selected_keys
                    if Path(selection[key]["path"]) == path
                    and selection[key].get("focus_mix", 0.0) == focus_mix
                ]
                if any(s["sha256"] != checkpoint_hash for s in choices):
                    raise ValueError("Selected weights changed")
                grid = [(s["mode"], s["value"]) for s in choices]
            guesses = {k: {} for k in grid}
            by_id = {c.id: c for c in clips}
            for name, probs in batched_scores(source, clips, model, focus_mix=focus_mix):
                spans = (
                    alternatives(probs, classic[name])
                    if any(k in ("fusion", "adaptive") for k, _ in grid)
                    else []
                )
                if name not in quality and any(k == "adaptive" for k, _ in grid):
                    c = by_id[name]
                    quality[name] = carrier_quality(read_clip(source.parent, c), c.rate)
                for mode, value in grid:
                    if mode == "adaptive":
                        hyp = fuse(spans, value * (0.45 + 0.95 * quality[name]))
                    elif mode == "fusion":
                        hyp = fuse(spans, value)
                    elif mode == "lm":
                        hyp = transcribe(probs, model, 5, prior=prior, prior_weight=value)
                    else:
                        hyp = transcribe(probs, model, value)
                    guesses[mode, value][name] = hyp
            for (mode, value), guess in guesses.items():
                if args.predictions and args.evaluate:
                    args.predictions.mkdir(parents=True, exist_ok=True)
                    filename = args.predictions / f"{split}-{mode}.jsonl"
                    filename.write_text(
                        "".join(json.dumps(dict(id=c.id, text=guess[c.id])) + "\n" for c in clips),
                        encoding="utf8",
                    )
                result = dict(
                    path=path.as_posix(),
                    sha256=checkpoint_hash,
                    split=split,
                    mode=mode,
                    value=value,
                    focus_mix=focus_mix,
                    scores=score(clips, guess),
                )
                if mode == "lm":
                    result.update(text_prior=prior_path.as_posix(), prior_sha256=digest(prior_path))
                report["results"].append(result)
                print(path, split, mode, value, result["scores"]["all"]["edits"], flush=True)
            if args.classical and all(c.id in classic for c in clips):
                report.setdefault("classical", {})[split] = score(clips, classic)
    if args.select:
        select_winners(report)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
