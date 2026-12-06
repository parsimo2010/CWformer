"""Generate paired, capture-isolated receiver stress cases for decoder selection or testing."""

import argparse
import base64
from collections import defaultdict
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import wave

import numpy as np
from scipy.signal import butter, hilbert, sosfilt

from neural_decoder.field_data import Clip, catalog, read_clip
from neural_decoder.hybrid_audio import carrier, change_tempo
from neural_decoder.listen_fusion import MorseDecode


def cases(root, pool, seed, count):
    rng = np.random.default_rng(seed)
    by_capture = defaultdict(list)
    for clip in pool:
        if 1.2 <= clip.frames / clip.rate <= 12 and clip.snr is not None and clip.snr >= 10:
            by_capture[clip.capture].append(clip)
    order = [list(rng.permutation(group)) for group in by_capture.values()]
    parents = []
    while len(parents) < count and any(order):
        parents.extend(group.pop() for group in order if group)
    for clip in parents[:count]:
        x = read_clip(root, clip)
        sr = clip.rate
        f = carrier(x, sr)
        other = pool[int(rng.integers(len(pool)))]
        if other.sha == clip.sha:
            candidates = [candidate for candidate in pool if candidate.sha != clip.sha]
            if not candidates:
                raise ValueError("A real interference fixture needs two distinct waveforms")
            other = candidates[int(rng.integers(len(candidates)))]
        y = read_clip(root, other)
        if other.rate != sr or sr != 8000:
            raise ValueError("Challenge requires the native 8 kHz field corpus")
        rival = hilbert(y) * np.exp(
            2j
            * np.pi
            * np.arange(len(y))
            / sr
            * (f - carrier(y, sr) + rng.choice([-1, 1]) * rng.uniform(65, 160))
        )
        rival = rival.real
        qrm = x.copy()
        start = int(0.25 * sr)
        n = min(len(x) - start, len(y))
        rms = lambda z: np.sqrt(np.mean(z**2) + 1e-12)
        qrm[start : start + n] += rival[:n] * (0.5 * rms(x) / rms(rival[:n]))
        noise = sosfilt(
            butter(3, [max(30, f - 125), f + 125], fs=sr, btype="bandpass", output="sos"),
            rng.normal(size=len(x)),
        )
        weak = x + noise * (rms(x) / rms(noise))
        # Vary local tempo continuously in short contiguous sections, preserving carrier pitch.
        blocks = np.array_split(weak, max(1, round(len(x) / (0.45 * sr))))
        warped = np.concatenate([change_tempo(block, rng.uniform(0.72, 1.33), sr) for block in blocks])
        for tag, audio in (("added-noise", weak), ("adjacent-station", qrm), ("uneven-tempo-noise", warped)):
            yield clip, tag, other.id if tag == "adjacent-station" else None, audio


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog", type=Path, required=True)
    p.add_argument("--split", choices=["valid", "test"], required=True)
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--include-classical", action="store_true", help="Also compute optional MorseDecode predictions"
    )
    p.add_argument("--morsedecode", type=Path, default=Path.home() / "MorseDecode")
    args = p.parse_args()
    clips, meta = catalog(args.catalog)
    pool = [c for c in clips if c.split == args.split and c.frames >= 0.5 * c.rate]
    seed = 72551 if args.split == "valid" else 99281
    args.out.mkdir(parents=True, exist_ok=True)
    folder = args.out / "audio"
    folder.mkdir(exist_ok=True)
    classic = MorseDecode(args.morsedecode) if args.include_classical else None
    records = []
    try:
        for c, tag, rival, x in cases(args.catalog.parent, pool, seed, args.count):
            raw = np.round(x * (32760 / max(1, np.abs(x).max()))).astype("<i2").tobytes()
            clip = replace(
                c,
                id=c.id + "-" + tag,
                frames=len(x),
                start=0,
                end=len(x),
                wpm=None,
                snr=None,
                jitter=None,
                sha=hashlib.sha256(raw).hexdigest(),
                tags=(tag,),
            )
            with wave.open(str(folder / (clip.id + ".wav")), "wb") as wav:
                wav.setparams((1, 2, c.rate, 0, "NONE", "not compressed"))
                wav.writeframes(raw)
            transcript = None
            if classic is not None:
                classic.request(start=c.rate)
                pcm = (np.frombuffer(raw, "<i2").astype("<f4") / 32768).tobytes()
                classic.request(pcm=base64.b64encode(pcm).decode())
                transcript = classic.request(finish=True)
            records.append(dict(clip=asdict(clip), parent=c.id, rival=rival, classical=transcript))
    finally:
        if classic is not None:
            classic.close()
    (args.out / "cases.json").write_text(
        json.dumps(dict(catalog=meta["sha256"], split=args.split, seed=seed, cases=records)), encoding="utf8"
    )


def load_challenge(path, catalog_hash, split):
    data = json.loads(path.read_bytes())
    if data["catalog"] != catalog_hash or data["split"] != split:
        raise ValueError("Challenge belongs to a different partition or corpus")
    return (
        [Clip(**r["clip"]) for r in data["cases"]],
        {r["clip"]["id"]: r["classical"] for r in data["cases"] if r["classical"] is not None},
    )


if __name__ == "__main__":
    main()
