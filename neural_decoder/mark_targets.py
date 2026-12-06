"""Build train-only keying supervision from the MorseDecode measurement and review archive."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import resample_poly
import torch

from neural_decoder.field_data import catalog, encode_reference, read_clip


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--morsedecode", type=Path, default=Path.home() / "MorseDecode")
    args = p.parse_args()
    sys.path.insert(0, str(args.morsedecode.resolve()))
    from benchmarks.cw import measure

    clips, meta = catalog(args.catalog)
    guides = measure.load_guides(args.catalog.parent / "review")
    data = json.loads(args.catalog.read_bytes())
    tones = {
        c["id"]: c.get("measurements", {}).get("tone_hz") for r in data["recordings"] for c in r["clips"]
    }

    def align(c):
        pitch = tones[c.id]
        if not pitch:
            return None
        try:
            codes, _ = measure.patterns(c.text)
        except KeyError:
            return None  # The acoustic transcript can still train without a timing guide.
        if not codes:
            return None
        x = read_clip(args.catalog.parent, c)
        base = x * np.exp(-2j * np.pi * pitch * np.arange(len(x)) / c.rate)
        base = resample_poly(base, 1000, c.rate)
        for sigma in [3, 5, 1.7]:
            env = np.abs(gaussian_filter1d(base, sigma))
            groups, method = measure.get_edges(env, codes, guides.get(c.id, {}), c.start / c.rate)
            if len(groups) == len(codes) and all(g is not None and len(g) for g in groups):
                edges = np.concatenate(groups)
                if edges.min() < -8 or edges.max() > len(env) + 8 or (np.diff(edges.ravel()) < 0).any():
                    return None
                return c.id, dict(
                    sha=c.sha,
                    pitch=pitch,
                    method=method,
                    edges_ms=edges.tolist(),
                    ends_ms=[int(g[-1, 1]) for g in groups],
                )
        return None

    with ThreadPoolExecutor(6) as pool:
        rows = dict(row for row in pool.map(align, (c for c in clips if c.split == "train")) if row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(catalog=meta["sha256"], rows=rows)), encoding="utf8")
    print(len(rows), Counter(r["method"] for r in rows.values()))


class MarkTargets:
    def __init__(self, path, field, frame_ms=10.0):
        data = json.loads(path.read_bytes())
        self.rows = data["rows"]
        train = {c.id: c for c in field.clips if c.split == "train"}
        if data["catalog"] != field.meta["sha256"] or any(
            k not in train or r["sha"] != train[k].sha for k, r in self.rows.items()
        ):
            raise ValueError("Mark cache does not match the training partition and PCM")
        self.frame_ms = frame_ms
        self.tokens = {
            k: [i for i in encode_reference(train[k].text, extended=True) if i != 1] for k in self.rows
        }
        self.word_gaps = {}
        for k, r in self.rows.items():
            tokens = encode_reference(train[k].text, extended=True)[1:-1]
            positions = [i for i, token in enumerate(tokens) if token != 1]
            ends = r["ends_ms"]
            self.word_gaps[k] = [
                (round((160 + ends[j] + 60) / (2 * frame_ms)),
                 round((160 + min(ends[j] + 1100, ends[j + 1] + 20)) / (2 * frame_ms)),
                 positions[j + 1] > positions[j] + 1)
                for j in range(len(positions) - 1)
            ]

    def batch(self, clip_ids, rows):
        annotations, windows = [], []
        for i, (name, (x, _, _)) in enumerate(zip(clip_ids, rows)):
            r = self.rows.get(name)
            if r is None:
                annotations.append((np.array([], dtype=bool), 700.0))
                continue
            times = np.arange(len(x)) * self.frame_ms - 160
            # Edges alternate down/up. At exact boundaries the new state applies.
            marks = np.searchsorted(np.ravel(r["edges_ms"]), times, side="right") % 2 == 1
            annotations.append((marks, r["pitch"]))
            for end, token in zip(r["ends_ms"], self.tokens[name], strict=True):
                frame = max(0, round((160 + end) / (2 * self.frame_ms)))
                windows.append((i, token, frame))
        return annotations, windows


def guided_loss(log_probs, windows, lengths, frame_ms=20.0):
    """Reward symbol mass within 300 ms after its measured final mark."""
    indices = torch.tensor(windows, device=log_probs.device)
    batch, token, start = indices.unbind(1)
    frames = start[:, None] + torch.arange(round(300 / frame_ms) + 1, device=log_probs.device)
    limits = torch.tensor(lengths, device=log_probs.device)[batch]
    valid = frames < limits[:, None]
    values = log_probs[frames.clamp(max=len(log_probs) - 1), batch[:, None], token[:, None]]
    return -values.masked_fill(~valid, -1e4).logsumexp(1).clamp(max=0).mean()


def word_gap_loss(log_probs, lengths, windows):
    """Supervise the strongest space emission between consecutive reviewed characters."""
    batch, start, end, word = torch.tensor(windows, device=log_probs.device).long().T
    steps = torch.arange(int((end - start).max()) + 1, device=log_probs.device)
    frames = start[:, None] + steps
    stop = torch.minimum(end, torch.as_tensor(lengths, device=log_probs.device)[batch] - 1)
    log_space = log_probs[frames.clamp(0, len(log_probs) - 1), batch[:, None], 1]
    peak = log_space.masked_fill(frames > stop[:, None], -1e4).amax(dim=1)
    # log(1 - p) remains finite if the space posterior saturates.
    no_space = torch.log(-torch.expm1(peak.clamp(max=-1e-6)))
    return -torch.where(word.bool(), peak, no_space).mean()


if __name__ == "__main__":
    main()
