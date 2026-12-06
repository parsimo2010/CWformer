"""Cache teacher posteriors for training clips only, on the two built-in time grids."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from neural_decoder.field_data import catalog


class Teacher:
    def __init__(self, directory, catalog_id):
        self.info = json.loads((directory / "teacher.json").read_text(encoding="utf-8"))
        if self.info["catalog"] != catalog_id or self.info["grid_ms"] != 20:
            raise ValueError("Teacher cache must come from this corpus and the warm model's 20 ms grid")
        self.values = np.load(directory / "teacher.npy", mmap_mode="r")

    def batch(self, ids, lengths, storage_len, classes):
        probability = np.zeros((storage_len, len(ids), classes), np.float32)
        weight = np.zeros((storage_len, len(ids)), np.float32)
        for j, (id_, length) in enumerate(zip(ids, lengths)):
            loc = self.info["spans"].get(id_)
            if loc is None:
                continue
            start, n, confidence = loc
            if confidence == 0:
                continue
            # The two centered STFTs start at the same time. Match a compact 10 ms
            # frame to its nearest 20 ms teacher frame; padded frames get no loss.
            nearest = np.minimum(np.arange(length) // 2, n - 1)
            probs = self.values[start:start+n][nearest].astype(np.float32)
            # Rebalance the rare symbol/space peaks against the abundant CTC blank.
            weight[:length, j] = confidence * (0.2 + 5.0 * (1.0 - probs[:, 0]))
            probability[:length, j] = probs
        return torch.from_numpy(probability), torch.from_numpy(weight)


@torch.inference_mode()
def cached_scores(model, field, device):
    from neural_decoder.train_field import frame_bucket, pack

    groups = {}
    for idx in field.train_ids:
        n = field.span[idx][1]
        groups.setdefault(frame_bucket(n, max(n, 4096)), []).append(idx)
    for shape, ids in groups.items():
        b = max(1, min(40, 7000 // shape))
        for start in range(0, len(ids), b):
            picked = ids[start:start+b]
            rows = [field.row(i) for i in picked]
            x, lengths, _, _ = pack(rows, pad_to=shape)
            with torch.autocast(device.type, dtype=torch.bfloat16,
                                enabled=device.type == "cuda" and torch.cuda.is_bf16_supported()):
                out = model.forward_features(x.to(device))[0].transpose(0, 1).cpu().numpy()
            for i, logits, n in zip(picked, out, lengths):
                yield field.clips[i].id, logits[:n].copy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog", required=True, type=Path)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--warm-cache", type=Path, help="Read verified features from the existing warm training cache")
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args()
    # Lazy imports keep the cache reader independent of the training entry point.
    from neural_decoder.field_eval import batched_scores
    from neural_decoder.train_field import Field, distance, greedy, load_model, normalize

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    model = load_model(args.checkpoint, device)
    if model.config.mel.sample_rate != 16000 or model.config.mel.hop_length != 160:
        raise ValueError("Distillation source must be the warm model")
    clips, meta = catalog(args.catalog)
    clips = [c for c in clips if c.split == "train"]
    labels = {c.id: normalize(c.text) for c in clips}
    args.out.mkdir(parents=True, exist_ok=True)
    # Conservative upper bound. The sidecar's spans hold exact per-clip lengths.
    rows = sum(int((c.frames / c.rate + 0.50) * 50) + 2 for c in clips)
    tmp = args.out / "teacher.partial.npy"
    store = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(rows, model.config.num_classes))
    spans = {}
    pos = 0
    stream = (cached_scores(model, Field(args.catalog, "warm", args.warm_cache, 6), device)
              if args.warm_cache else batched_scores(args.catalog, clips, model))
    for i, (id_, lp) in enumerate(stream):
        ref = labels[id_]
        errors = distance(ref, normalize(greedy(lp.argmax(-1)))) / len(ref)
        confidence = 1.0 if errors == 0 else 0.30 if errors <= 0.25 else 0.0
        store[pos:pos+len(lp)] = np.exp(lp)
        spans[id_] = (pos, len(lp), confidence)
        pos += len(lp)
        if (i + 1) % 2000 == 0:
            print(f"Cached {i + 1}/{len(clips)} training clips", flush=True)
    store.flush()
    del store
    with args.checkpoint.open("rb") as ckpt:
        digest = hashlib.file_digest(ckpt, "sha256").hexdigest()
    tmp.replace(args.out / "teacher.npy")
    partial = args.out / "teacher.partial.json"
    partial.write_text(json.dumps({"catalog": meta["sha256"], "grid_ms": 20, "teacher_sha256": digest,
                                   "spans": spans}), encoding="utf-8")
    partial.replace(args.out / "teacher.json")
    print(f"Cached {len(spans)} train clips, {sum(s[-1] > 0 for s in spans.values())} used for distillation", flush=True)


if __name__ == "__main__":
    main()
