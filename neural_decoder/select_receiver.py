"""Compare single acoustic networks on the prospectively weighted development cohorts."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import soundfile as sf
import torch
from neural_decoder.checkpoint_io import load_checkpoint

from neural_decoder.field_challenge import load_challenge
from neural_decoder.field_data import Features, catalog
from neural_decoder.field_eval import batch, score
from neural_decoder.greedy_receiver import acoustic_model
from neural_decoder.rf_pairs import sha256
from neural_decoder.train_field import distance, greedy, normalize, pack

ROOT = Path("runs/receiver-views")
BENCH = Path("benchmarks/receiver-views")
RF_ARMS = ("receiver-wide", "rf", "narrow-wide", "control")
PHASE_ARMS = ("twenty-phase", "twenty-magnitude")
LOCAL_ARMS = (
    "wide-with-local",
    "wide-control",
    "previous-with-local",
    "previous-control",
)


def checkpoint_paths(partial):
    paths = [
        Path("runs/v3-publication/cwformer-field-v3-single.pt"),
        ROOT / "receiver-transfer.pt",
    ]
    selection = Path("runs/strict-field/selection.json")
    if selection.exists():
        winner = json.loads(selection.read_bytes())["neural"]
        if sha256(Path(winner["path"])) != winner["sha256"]:
            raise ValueError("Twelve-trial winner changed")
        paths.append(Path(winner["path"]))
    elif not partial:
        raise ValueError("Waiting for completed original comparison")
    for arm in (*RF_ARMS, *LOCAL_ARMS, *PHASE_ARMS):
        folder = ROOT / "trials" / arm
        end = 1800 if arm in RF_ARMS else 2400 if arm in PHASE_ARMS else 2700
        log, last = folder / "log.txt", folder / "last.pt"
        if (
            not log.exists()
            or not last.exists()
            or not any(
                line.startswith("{")
                and '"valid":' in line
                and json.loads(line).get("step") == end
                for line in log.read_text(encoding="utf8").splitlines()
                if line.endswith("}")
            )
        ):
            if partial:
                continue
            raise ValueError(f"Incomplete training arm {arm}")
        if (
            load_checkpoint(last, mmap=True)["step"]
            != end
        ):
            if partial:
                continue
            raise ValueError(f"Expected {end} updates for {arm}")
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
        paths.extend((folder / "best.pt", ema))
    return paths


@torch.inference_mode()
def local_score(manifest, folder, model):
    frontend = Features(model.config.mel)
    rows = sorted(manifest["cases"], key=lambda c: c["end"] - c["start"])
    copies = {}
    cursor = 0
    while cursor < len(rows):
        batch_end = cursor + 1
        while batch_end < len(rows) and batch_end - cursor < 20:
            candidate = rows[batch_end]
            if (candidate["end"] - candidate["start"] + 0.48) * 100 * (
                batch_end - cursor + 1
            ) > 6000:
                break
            batch_end += 1
        block = rows[cursor:batch_end]
        samples = []
        for row in block:
            with sf.SoundFile(folder / row["path"]) as f:
                left, right = (
                    round(row["start"] * f.samplerate),
                    round(row["end"] * f.samplerate),
                )
                if not 0 <= left < right <= f.frames:
                    raise ValueError(
                        f"Development bounds outside original channel {row['id']}"
                    )
                f.seek(left)
                audio = f.read(right - left, dtype="float32", always_2d=True)[
                    :, row.get("channel", 0)
                ]
                samples.append((frontend(audio, f.samplerate), [], row["id"]))
        x, lengths, _, _ = pack(samples, align=16)
        feature_lengths = torch.tensor([len(s[0]) for s in samples])
        outputs = model.forward_features(x, feature_lengths)[0].argmax(-1).T.cpu().numpy()
        for row, tokens, n in zip(block, outputs, lengths, strict=True):
            copies[row["id"]] = normalize(greedy(tokens[:n]))
        cursor = batch_end
    chars = sum(len(normalize(r["text"])) for r in rows)
    errors = sum(distance(normalize(r["text"]), copies[r["id"]]) for r in rows)
    return {
        "clips": len(rows),
        "edits": errors,
        "characters": chars,
        "cer": errors / chars,
        "predictions": copies,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--partial",
        action="store_true",
        help="Cache all eligible completed arms and available development sets",
    )
    p.add_argument("--out", type=Path, default=ROOT / "selection.json")
    args = p.parse_args()
    if args.partial and args.out == ROOT / "selection.json":
        args.out = ROOT / "interim.json"
    catalog_path = Path("data/morsedecode-cw/corpus.json")
    clips, meta = catalog(catalog_path)
    regular = [c for c in clips if c.split == "valid"]
    ids = {c.id for c in regular}
    sets = [("natural", catalog_path, regular, None)]
    for name, path in (
        ("stress", Path("runs/v3-challenge-valid/cases.json")),
        ("rf", ROOT / "diagnostic/cases.json"),
    ):
        children, _ = load_challenge(path, meta["sha256"], "valid")
        for row in json.loads(path.read_bytes())["cases"]:
            if row["parent"] not in ids or (row["rival"] and row["rival"] not in ids):
                raise ValueError("Development RF parent outside its partition")
        sets.append((name, path, children, None))
    for name, path, audio in [
        (
            "dec5",
            BENCH / "local-development.json",
            Path("runs/strict-field/rf-dev/blind"),
        ),
        ("new-20m", BENCH / "new-20m-valid.json", Path("runs/new-20m/valid/audio")),
        ("new-40m", BENCH / "new-40m-valid.json", Path("runs/new-40m/valid/audio")),
    ]:
        if not path.exists() and args.partial:
            continue
        manifest = json.loads(path.read_bytes())
        if name != "dec5" and not manifest["corpus"].endswith("-valid"):
            raise ValueError("Expected reserved development timeline")
        for row in manifest["files"]:
            if sha256(audio / row["path"]) != row["sha256"]:
                raise ValueError(f"Development audio changed {row['path']}")
        sets.append((name, path, manifest, audio))
    code = Path(__file__).resolve().parent
    dependencies = [
        "select_receiver",
        "field_data",
        "field_eval",
        "dual_frontend",
        "phase_evidence",
        "cwformer",
        "conformer",
        "morse_head",
        "carrier_encoder",
        "train_field",
        "rope",
        "greedy_receiver",
    ]
    source_id = hashlib.sha256(
        "".join(sha256(code / (n + ".py")) for n in dependencies).encode()
    ).hexdigest()
    cache = ROOT / "development-scores"
    cache.mkdir(parents=True, exist_ok=True)
    inputs = {name: sha256(path) for name, path, _, _ in sets}
    all_rows = []
    for checkpoint in checkpoint_paths(args.partial):
        digest = sha256(checkpoint)
        scores = {}
        model = None
        params = None
        for name, path, material, audio in sets:
            key = "|".join(
                [
                    digest,
                    source_id,
                    inputs[name],
                    name,
                    str(torch.__version__),
                    "cpu-fp32-2x1",
                ]
            )
            dst = cache / (hashlib.sha256(key.encode()).hexdigest() + ".json")
            if dst.exists():
                result = json.loads(dst.read_bytes())
            else:
                if model is None:
                    model = acoustic_model(checkpoint)
                if audio is None:
                    predictions = batch(path, material, model, 1)
                    evaluated = dict(
                        score(material, predictions)["all"], predictions=predictions
                    )
                else:
                    evaluated = local_score(material, audio, model)
                result = dict(
                    **evaluated, params=sum(v.numel() for v in model.parameters())
                )
                if sha256(checkpoint) != digest:
                    raise ValueError(
                        f"Checkpoint changed during selection {checkpoint}"
                    )
                tmp = dst.with_suffix(".partial")
                tmp.write_bytes(json.dumps(result, separators=(",", ":")).encode())
                tmp.replace(dst)
            params = result["params"]
            scores[name] = {
                k: v for k, v in result.items() if k not in ("predictions", "params")
            }
            scores[name]["cache"] = dst.name
        local = [
            v["cer"] for k, v in scores.items() if k in ("dec5", "new-20m", "new-40m")
        ]
        objective = (
            0.50 * scores["natural"]["cer"]
            + 0.20 * scores["stress"]["cer"]
            + 0.15 * sum(local) / len(local)
            + 0.15 * scores["rf"]["cer"]
        )
        row = {
            "path": checkpoint.as_posix(),
            "sha256": digest,
            "mode": "greedy",
            "value": 1,
            "params": params,
            "development": scores,
            "objective": objective,
        }
        all_rows.append(row)
        print(
            checkpoint,
            {k: r["edits"] for k, r in scores.items()},
            objective,
            flush=True,
        )
    winner = min(
        all_rows,
        key=lambda r: (r["objective"], r["development"]["natural"]["cer"], r["params"]),
    )
    report = {
        "catalog": meta["sha256"],
        "inputs": inputs,
        "selection_code": source_id,
        "phase_protocol": sha256(BENCH / "phase-study.md"),
        "catalogs_locked": True,
        "partial": args.partial,
        "torch": str(torch.__version__),
        "device": "cpu",
        "precision": "float32",
        "candidates": all_rows,
        "neural": winner,
        "winner_before_phase_study": min(
            (r for r in all_rows if Path(r["path"]).parent.name not in PHASE_ARMS),
            key=lambda r: (
                r["objective"],
                r["development"]["natural"]["cer"],
                r["params"],
            ),
        ),
    }
    args.out.write_bytes((json.dumps(report, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
