"""Replay JSON cases through a single ONNX Runtime stream at native audio rates."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import soundfile as sf

from deploy.field5 import Model, Stream


def normalize(text):
    return " ".join(text.upper().split()).replace("=", "<BT>").replace("+", "<AR>")


def load_manifest(path):
    cases = json.loads(path.read_bytes())["cases"]
    ids = set()
    if not cases:
        raise ValueError("No cases")
    for case in cases:
        if not case["id"] or case["id"] in ids:
            raise ValueError("Case IDs must be present and unique")
        ids.add(case["id"])
        if not case["path"] or not isinstance(case["text"], str):
            raise ValueError("Expected an audio path and literal text")
    return cases


def distance(a, b):
    last = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(last[j]+1, row[-1]+1, last[j-1]+(x != y)))
        last = row
    return last[-1]


def rates(ce, nc, we, nw):
    return dict(character_edits=ce, characters=nc, word_edits=we, words=nw,
                cer=ce/nc if nc else None, wer=we/nw if nw else None)


def score(case, hypothesis):
    ref, hyp = normalize(case["text"]), normalize(hypothesis)
    a, b = ref.split(), hyp.split()
    return dict(id=case["id"], reference=ref, hypothesis=hyp,
                metadata={k: v for k, v in case.items() if k not in ("id", "text")},
                **rates(distance(ref, hyp), len(ref), distance(a, b), len(a)))


def aggregate(rows):
    eligible = [r for r in rows if not r["metadata"].get("uncertain")]
    return dict(scored=len(eligible), excluded=len(rows) - len(eligible),
                **rates(*(sum(r[k] for r in eligible) for k in
                          ("character_edits", "characters", "word_edits", "words"))))


def replay(model, case, root, scores=None):
    with sf.SoundFile(root / case["path"]) as wav:
        rate = wav.samplerate
        first = round(case.get("start", 0)*rate)
        stop = wav.frames if case.get("end") is None else round(case["end"]*rate)
        channel = case.get("channel", 0)
        if not (0 <= first < stop <= wav.frames and 0 <= channel < wav.channels):
            raise ValueError(f"Invalid interval or channel in {case['id']}")
        wav.seek(first)
        remaining = stop - first
        start = time.perf_counter()
        stream = Stream(model, rate)
        observe = None if scores is None else scores.append
        parts = []
        while remaining:
            x = wav.read(min(remaining, round(rate*.12)), dtype="float32", always_2d=True)
            if not len(x):
                raise EOFError(case["path"])
            parts.append(stream.feed(x[:, channel], observe=observe))
            remaining -= len(x)
        parts.append(stream.feed([], final=True, observe=observe))
        elapsed = time.perf_counter() - start
    return dict(**score(case, "".join(parts)), seconds=(stop-first)/rate, elapsed=elapsed)


def evaluate(manifest, model_path, root, output, cache=None):
    model = Model(model_path)
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in load_manifest(manifest):
        scores = [] if cache else None
        row = replay(model, case, root, scores)
        rows.append(row)
        if cache:
            key = hashlib.sha256(case["id"].encode()).hexdigest()
            np.savez(cache / (key+".npz"), scores=np.vstack(scores), text=row["hypothesis"])
    summary = aggregate(rows)
    summary["rtf"] = sum(r["elapsed"] for r in rows)/sum(r["seconds"] for r in rows)
    report = dict(model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
                  manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                  summary=summary, samples=rows)
    output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--audio-root", type=Path)
    p.add_argument("--model", default=Path("web/int8.onnx"), type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--cache", type=Path, help="Optional output directory for frame log probabilities")
    args = p.parse_args()
    print(evaluate(args.manifest, args.model, args.audio_root or args.manifest.parent, args.output, args.cache))
