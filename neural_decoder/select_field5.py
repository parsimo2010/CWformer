"""Compare single acoustic networks on locked development copies with the field study objective."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from filelock import FileLock

from neural_decoder import verified_cw as cw
from neural_decoder.checkpoint_io import load_checkpoint
from neural_decoder.field5_data import BENCH, LOCAL, ROOT, read, records, sources
from neural_decoder.field_challenge import load_challenge
from neural_decoder.field_data import Features, catalog, mel_config, read_clip
from neural_decoder.field_eval import score
from neural_decoder.greedy_receiver import acoustic_model
from neural_decoder.rf_pairs import sha256
from neural_decoder.select_continuous import conversation_objective
from neural_decoder.train_field import distance, greedy, normalize, pack

OLD = Path("runs/receiver-views")
V4 = Path("runs/greedy-risk/selection.json")
CONTROL = Path("runs/local-carriers/selection.json")
STRESS = ("added-noise", "uneven-tempo-noise", "adjacent-station")


def old_cohorts():
    base = read(OLD / "selection-base.json")
    location = ROOT / "dec06/corpus.json"
    clips, meta = catalog(location)
    valid = [c for c in clips if c.split == "valid"]
    sets = {"natural": (location, valid, None)}
    for name, path in (
        ("stress", Path("runs/v3-challenge-valid/cases.json")),
        ("rf", OLD / "diagnostic/cases.json"),
    ):
        cs, _ = load_challenge(path, meta["sha256"], "valid")
        sets[name] = (path, cs, None)
    views = Path("benchmarks/receiver-views")
    for name, path, folder in (
        ("dec5", views / "local-development.json", Path("runs/strict-field/rf-dev/blind")),
        ("new-20m", views / "new-20m-valid.json", Path("runs/new-20m/valid/audio")),
        ("new-40m", views / "new-40m-valid.json", Path("runs/new-40m/valid/audio")),
        ("club", OLD / "contests/valid.json", OLD / "contests/originals"),
    ):
        material = read(path)
        if any(sha256(folder / r["path"]) != r["sha256"] for r in material["files"]):
            raise ValueError(f"Development audio changed for {name}")
        sets[name] = path, material["cases"], folder
    if base["inputs"] != {k: sha256(v[0]) for k, v in sets.items() if k != "club"}:
        raise ValueError("Prior development set changed")
    root = Path("benchmarks/continuous-field")
    ref = root / "development.json"
    folder = Path("runs/continuous-field/originals")
    material = read(ref)
    for r in read(root / "sources.json"):
        if r["split"] != "development":
            continue
        if sha256(folder / r["path"]) != r["playback_sha256"]:
            raise ValueError("Changed development conversation")
        sets["conversation-" + r["date"]] = (
            ref,
            [x for x in material["cases"] if x["source"] == r["id"]],
            folder,
        )
    if read(V4)["inputs"] != {k: sha256(v[0]) for k, v in sets.items()}:
        raise ValueError("Legacy cohorts differ from v4 selection")
    sets["minus36"] = (location, valid, None)
    return sets


def tail_cohorts(folder):
    groups = [[], []]
    for c, _ in records(folder, sources()):
        if c.capture in LOCAL and c.split == "valid":
            groups[LOCAL.index(c.capture)].append(c)
    if any(not group for group in groups):
        raise ValueError("Both reserved local tails must have eligible new review")
    return {
        name: (folder / "lock.json", group, None)
        for name, group in zip(("tail20", "tail40"), groups)
    }


def identity(name, manifest, material, audio):
    ids = [(c.id, c.sha) for c in material] if audio is None else [c["id"] for c in material]
    serialized = json.dumps(
        [name, sha256(manifest), ids, str(torch.__version__), 1], separators=(",", ":")
    )
    return hashlib.sha256(serialized.encode()).hexdigest()


def case_features(front, case, audio):
    with sf.SoundFile(audio / case["path"]) as f:
        a, b = round(case["start"] * f.samplerate), round(case["end"] * f.samplerate)
        if not 0 <= a < b <= f.frames:
            raise ValueError("Invalid original file bounds")
        f.seek(a)
        x = f.read(b - a, dtype="float32", always_2d=True)[:, case.get("channel", 0)]
        return front(x, f.samplerate)


def blocks(name, manifest, material, audio):
    """Match the previous selection's sample boundaries, batch order and padded lengths."""
    front = Features(mel_config("receiver"))

    def duration(row):
        return row.frames / row.rate if audio is None else row["end"] - row["start"]

    cases = sorted(material, key=duration)
    pos = 0
    while pos < len(cases):
        end = pos + 1
        while end < len(cases) and end - pos < 20:
            seconds = duration(cases[end]) + 0.48
            size = seconds * 8000 / 80 + 1 if audio is None else seconds * 100
            if size * (end - pos + 1) > 6000:
                break
            end += 1
        rows = []
        for case in cases[pos:end]:
            if audio is None:
                x = read_clip(manifest.parent, case)
                if name == "minus36":
                    x *= np.float32(10 ** (-36 / 20))
                rows.append((front(x, case.rate), [], case.id))
            else:
                rows.append((case_features(front, case, audio), [], case["id"]))
        yield rows
        pos = end


def prepare(name, items):
    sha = identity(name, *items)
    path = ROOT / "development" / "features" / sha
    path.mkdir(exist_ok=True, parents=True)
    info = path / "index.json"
    with FileLock(path / "write.lock"):
        if not info.exists():
            data = []
            for j, rows in enumerate(blocks(name, *items)):
                x, lengths, _, _ = pack(rows, align=16)
                file = path / f"{j}.npy"
                np.save(file, x.numpy(), allow_pickle=False)
                data.append(
                    dict(
                        file=file.name,
                        sha256=sha256(file),
                        ids=[r[2] for r in rows],
                        lengths=lengths,
                        features=[len(r[0]) for r in rows],
                    )
                )
            tmp = info.with_suffix(".partial")
            tmp.write_bytes(json.dumps(dict(id=sha, blocks=data)).encode())
            tmp.replace(info)
    return path


@torch.inference_mode()
def predict(model, path):
    result = {}
    record = read(path / "index.json")
    if record["id"] != path.name:
        raise ValueError("Development feature identity changed")
    for row in record["blocks"]:
        file = path / row["file"]
        if sha256(file) != row["sha256"]:
            raise ValueError("Cached calibration input changed")
        x = torch.from_numpy(np.load(file, allow_pickle=False))
        lengths = torch.tensor(row["features"])
        outputs = model.forward_features(x, lengths)[0].argmax(-1).T.cpu().numpy()
        for name, t, n in zip(row["ids"], outputs, row["lengths"], strict=True):
            if name in result:
                raise ValueError("Repeated development ID")
            result[name] = normalize(greedy(t[:n]))
    return result


def summarize(name, items, predictions):
    _, rows, audio = items
    if audio is None:
        if {r.id for r in rows} != set(predictions):
            raise ValueError("Missing field predictions")
        metrics = score(rows, predictions)
        result = metrics["all"]
        if name == "stress":
            result["conditions"] = {k: metrics[k] for k in STRESS}
        return result
    if {r["id"] for r in rows} != set(predictions):
        raise ValueError("Missing session predictions")
    characters = sum(len(normalize(r["text"])) for r in rows)
    edits = sum(distance(normalize(r["text"]), normalize(predictions[r["id"]])) for r in rows)
    return dict(clips=len(rows), characters=characters, edits=edits, cer=edits / characters)


def objective(metrics):
    old = conversation_objective(metrics)
    stress = sum(metrics["stress"]["conditions"][k]["cer"] for k in STRESS) / 3
    gain = metrics["minus36"]["cer"]
    partial = (0.6 * old + 0.1 * stress + 0.05 * gain) / 0.75
    result = dict(
        continuous_objective=old, stress_mean=stress, gain=gain, partial_objective=partial
    )
    if "tail20" in metrics and "tail40" in metrics:
        tail = (metrics["tail20"]["cer"] + metrics["tail40"]["cer"]) / 2
        result.update(tails=tail, objective=0.75 * partial + 0.25 * tail)
    return result


def scoring_lock():
    return dict(
        amendment=sha256(cw.RULE),
        scorer=sha256(Path(cw.__file__)),
        edges=sha256(cw.EVIDENCE),
        extraction=sha256(BENCH / "edge_evidence.py"),
    )


def rescore(row, sets, rules, target):
    metrics, strict, changes = {}, {}, {}
    for name, items in sets.items():
        code = identity(name, *items)
        cache = target / (code + ".json")
        if row["predictions"].get(name) != cache.name:
            raise ValueError("Missing original predictions")
        data = read(cache)
        if data["checkpoint"] != row["sha256"] or data["features"] != code:
            raise ValueError("Prediction identity changed")
        if rules[name]["manifest"] != sha256(items[0]):
            raise ValueError("Rule references changed")
        m, s, delta = cw.paired(name, items, data["predictions"], rules[name], summarize)
        if s != row["development"][name]:
            raise ValueError("Original score did not reproduce")
        metrics[name] = m
        strict[name] = s
        changes[name] = delta
    if set(strict) != set(row["development"]) or any(
        row[k] != v for k, v in objective(strict).items()
    ):
        raise ValueError("Original objective did not reproduce")
    result = dict(
        row,
        development=metrics,
        strict=dict(development=strict, **objective(strict)),
        changes=changes,
        scoring=scoring_lock(),
        **objective(metrics),
    )
    dest = target / "verified.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_bytes((json.dumps(result, indent=2) + "\n").encode())
    tmp.replace(dest)
    return result


def score_one(path, sets, prior=None, verify=False):
    code = sha256(path)
    target = ROOT / "development" / code
    target.mkdir(exist_ok=True, parents=True)
    snapshot = load_checkpoint(path, mmap=True, map_location="meta")
    recipe = snapshot["args"]
    incumbent = read(V4)["neural"]["sha256"] == code
    params = sum(p.numel() for p in snapshot["model_state_dict"].values())
    model = None
    metrics = {}
    paths = {}
    t = time.perf_counter()
    for name, items in sets.items():
        identity_hash = identity(name, *items)
        cache = target / (identity_hash + ".json")
        if not cache.exists():
            row = prior["development"].get(name) if prior else None
            if row and "cache" in row and not verify:
                results = read(OLD / "development-scores" / row["cache"])
                predictions = results["predictions"]
            else:
                if model is None:
                    model = acoustic_model(path)
                predictions = predict(model, prepare(name, items))
            result = summarize(name, items, predictions)
            if row:
                for k in ("clips", "edits", "characters"):
                    if row[k] != result[k]:
                        raise ValueError(
                            f"Replayed prior scores differ for {name} on {k}: {row[k]} vs {result[k]}"
                        )
            tmp = cache.with_suffix(".partial")
            tmp.write_bytes(
                json.dumps(
                    dict(checkpoint=code, features=identity_hash, predictions=predictions),
                    separators=(",", ":"),
                ).encode()
            )
            tmp.replace(cache)
        data = read(cache)
        if (data["checkpoint"], data["features"]) != (code, identity_hash):
            raise ValueError("Wrong development cache")
        metrics[name] = summarize(name, items, data["predictions"])
        paths[name] = cache.name
        print(
            path.name,
            name,
            metrics[name]["edits"],
            metrics[name]["characters"],
            round(time.perf_counter() - t, 1),
            flush=True,
        )
    if model is not None:
        params = sum(p.numel() for p in model.parameters())
    if prior:
        params = prior["params"]
    if sha256(path) != code:
        raise ValueError("Checkpoint modified during assessment")
    row = dict(
        path=path.as_posix(),
        sha256=code,
        profile=snapshot["profile"],
        mode="greedy",
        value=1,
        params=params,
        incumbent=incumbent,
        arm=recipe.get("arm"),
        seed=recipe.get("seed"),
        step=snapshot["step"],
        parent=recipe.get("parent_sha256"),
        survey=recipe.get("extra_sha256"),
        development=metrics,
        predictions=paths,
        **objective(metrics),
    )
    (target / "summary.json").write_bytes((json.dumps(row, indent=2) + "\n").encode())
    print("scored", path, row.get("objective", row["partial_objective"]), flush=True)
    return row


def key(row):
    return (
        row["objective"],
        row["development"]["natural"]["cer"],
        row["params"],
        not row["incumbent"],
        row["step"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoints", type=Path, nargs="*")
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--tails", type=Path)
    p.add_argument("--select", action="store_true")
    p.add_argument(
        "--rescore", action="store_true", help="Reconcile every complete cache without selecting"
    )
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    sets = old_cohorts()
    if args.tails:
        sets.update(tail_cohorts(args.tails))
    if args.prepare:
        for name, items in sets.items():
            print(name, prepare(name, items), flush=True)
        return
    previous = read(CONTROL)["candidates"] if CONTROL.exists() else [read(V4)["neural"]]
    files = args.checkpoints or [Path(r["path"]) for r in previous]
    if args.select and args.rescore:
        p.error("Choose selection or a cache-only check")
    revised = (
        cw.rules() if args.select or args.rescore or cw.EVIDENCE.exists() and args.tails else None
    )
    if args.select or args.rescore:
        if not args.tails or not CONTROL.exists():
            p.error("The final comparison requires the prior study and both local tails")
        files = [Path(r["path"]) for r in previous] + list(
            sorted((ROOT / "trials").glob("*/ema-*.pt"))
        )
    prior = {r["sha256"]: r for r in previous}
    rows = []
    for path in files:
        code = sha256(path)
        with FileLock(str(path) + ".field5.lock"):
            target = ROOT / "development" / code
            if args.rescore:
                if not (target / "summary.json").exists():
                    print("pending", path, flush=True)
                    continue
                row = read(target / "summary.json")
                if row["sha256"] != code or Path(row["path"]) != path:
                    raise ValueError("Wrong checkpoint cache")
                if set(row["development"]) != set(sets):
                    print("incomplete", path, flush=True)
                    continue
            else:
                row = score_one(path, sets, prior.get(code), args.verify)
            if revised:
                row = rescore(row, sets, revised, target)
                print("verified", path, row["strict"]["objective"], row["objective"], flush=True)
            rows.append(row)
    if args.rescore:
        print("replayed", len(rows), "of", len(files), flush=True)
    if not args.select:
        return
    if len({r["sha256"] for r in rows}) != len(rows) or not any(r["survey"] for r in rows):
        raise ValueError("Repeated checkpoint or missing new reception study")
    winner = min(rows, key=key)
    result = dict(
        partial=False,
        candidates=rows,
        neural=winner,
        protocol=sha256(BENCH / "protocol.md"),
        selection_code=sha256(Path(__file__)),
        inputs={k: sha256(v[0]) for k, v in sets.items()},
        previous_selection=sha256(CONTROL),
        scoring=scoring_lock(),
        catalog=sha256(ROOT / "dec06/corpus.json"),
    )
    path = ROOT / "selection.json"
    tmp = path.with_suffix(".partial")
    tmp.write_bytes((json.dumps(result, indent=2) + "\n").encode())
    tmp.replace(path)
    print("selected", winner["path"], winner["objective"])


if __name__ == "__main__":
    main()
