"""Construct a fixed paired receiver-tuning diagnostic from development RF and reviewed copy."""

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import soundfile as sf

from neural_decoder.field_data import catalog
from neural_decoder.rf_pairs import AUDIO_RATE, ReceiverViews, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--rf-cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    clips, meta = catalog(args.catalog)
    dataset = ReceiverViews(args.rf_cache, clips, meta, split="valid")
    rng = np.random.default_rng(761423)
    parents = [c for c in dataset.clips if 1 <= c.frames / AUDIO_RATE <= 18]
    ordered = list(rng.permutation(parents))
    selected = []
    # Prefer distinct RF/time intervals over multiple renders of one transmission.
    for c in ordered:
        info = dataset.meta[c.id]
        if any(
            a.capture == c.capture
            and abs(info["rf_offset_hz"] - dataset.meta[a.id]["rf_offset_hz"]) < 100
            and info["source_seconds"] < dataset.meta[a.id]["source_seconds"] + a.frames / AUDIO_RATE
            and dataset.meta[a.id]["source_seconds"] < info["source_seconds"] + c.frames / AUDIO_RATE
            for a in selected
        ):
            continue
        selected.append(c)
        if len(selected) == 96:
            break
    folder = args.out / "audio"
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    for i, parent in enumerate(selected):
        for j, regime in enumerate(("native", "noise", "adjacent", "fading")):
            seed = 309847 + 4 * i + j
            for shift in (0, 1000 if (i + j) % 2 else 2000):
                settings = {}
                audio, _ = dataset.pair(
                    parent, np.random.default_rng(seed), regime, shift, details=settings
                )
                pcm = np.clip(np.rint(audio * 32768), -32768, 32767).astype("<i2")
                name = f"{parent.id}-rf-{regime}-{shift}"
                clip = replace(
                    parent,
                    id=name,
                    sha=hashlib.sha256(pcm.tobytes()).hexdigest(),
                    start=0,
                    end=len(pcm),
                    tags=(regime, "shift" if shift else "base"),
                    snr=None,
                )
                sf.write(folder / (name + ".wav"), pcm, AUDIO_RATE, subtype="PCM_16")
                records.append(
                    {
                        "clip": asdict(clip),
                        "parent": parent.id,
                        "rival": settings["rival"],
                        "classical": None,
                        "regime": regime,
                        "shift_hz": shift,
                        "seed": seed,
                        "receiver": settings,
                    }
                )
    result = {
        "catalog": meta["sha256"],
        "rf_index": sha256(args.rf_cache / "index.json"),
        "split": "valid",
        "seed": 761423,
        "parents": len(selected),
        "cases": records,
    }
    (args.out / "cases.json").write_bytes((json.dumps(result, separators=(",", ":")) + "\n").encode())
    print(len(selected), len(records), sha256(args.out / "cases.json"), flush=True)


if __name__ == "__main__":
    main()
