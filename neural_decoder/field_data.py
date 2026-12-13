"""Capture-isolated MorseDecode data and deterministic replay for field training."""

from __future__ import annotations

import hashlib
import json
import math
import re
import wave
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.fft import rfft
from scipy.signal import firwin, resample_poly

import vocab
from neural_decoder.alphabet import EXTENDED_CODES, EXTENDED_PROSIGNS
from neural_decoder.mark_context import OFFSETS
from neural_decoder.mel_frontend import MelFrontendConfig, _create_mel_filterbank

CODEC = {"AR": "+", "BT": "=", "AS": "&"}  # Same keyed patterns, one class per pattern.
EXTRA_TOKENS = {tok: i for i, tok in enumerate(EXTENDED_CODES, vocab.num_classes)}
EXTRA_BY_ID = {i: tok for tok, i in EXTRA_TOKENS.items()}
VALID_DAYS = {"2026-11-19", "2026-11-20", "2026-12-05"}
SPELLING_PROFILES = {"keycode", "context", "pcen", "rhythm", "interctc", "receiver", "phase", "receiver-future", "receiver-level", "receiver-quiet", *OFFSETS}
EXTENDED_PROFILES = SPELLING_PROFILES | {"literal"}
TEST_CAPTURE = "HDSDR_20261206_170425Z_14046kHz_RF.wav"


def decode_token(idx):
    tok = vocab.idx_to_char.get(idx, EXTRA_BY_ID.get(idx, ""))
    return f"<{tok}>" if tok in vocab.PROSIGNS or tok in EXTENDED_PROSIGNS else ("<AS>" if tok == "&" else tok)


def encode_reference(text, *, synthetic=False, extended=False):
    """Field prosigns are explicitly bracketed. Bare `AR` is two letters."""
    text = " ".join(text.upper().split())
    if synthetic:
        # Upstream generator treats prosigns as single tokens only as whole words.
        text = " ".join(f"<{w}>" if w in vocab.PROSIGNS or (extended and w in EXTENDED_PROSIGNS) else w for w in text.split())
    tokens = re.findall(r"<[A-Z]+>|.", text)
    out = []
    for tok in tokens:
        if tok.startswith("<") and tok.endswith(">"):
            tok = tok[1:-1]
        tok = CODEC.get(tok, tok)
        if tok == "-" or (extended and tok in EXTRA_TOKENS):
            out.append(EXTRA_TOKENS[tok])
        elif tok in vocab.char_to_idx and tok != vocab.BLANK_TOKEN:
            out.append(vocab.char_to_idx[tok])
        else:
            raise ValueError(f"Unsupported target token {tok!r} in {text!r}")
    return ([1, *out, 1] if out else [])


@dataclass(frozen=True)
class Clip:
    id: str
    capture: str
    split: str
    text: str
    rate: int
    frames: int
    start: int
    end: int
    sha: str
    tags: tuple
    wpm: float | None
    snr: float | None
    jitter: float | None = None
    render_start_seconds: float = 0.


def catalog(path: Path):
    """All channels/rescans of an original capture inherit the same partition."""
    raw = path.read_bytes()
    recs = json.loads(raw)["recordings"]
    groups = {}
    rank = {"train": 0, "valid": 1, "test": 2, "original_holdout": 3}
    for rec in recs:
        ch = rec.get("channel", {})
        group = ch.get("capture_sha256", rec["sha256"])
        name = ch.get("capture_file", rec["file"])
        date = ch.get("capture_recorded_utc", rec.get("recorded_utc")) or ""
        split = ("original_holdout" if rec["usage"] == "holdout" else
                 "test" if name == TEST_CAPTURE else "valid" if date[:10] in VALID_DAYS else "train")
        if group not in groups or rank[split] > rank[groups[group]]:
            groups[group] = split
    cp = []
    for rec in recs:
        if rec.get("synthetic"):
            raise ValueError("Use the field catalog. Field-derived synthetic variants are excluded from training.")
        group = rec.get("channel", {}).get("capture_sha256", rec["sha256"])
        for c in rec["clips"]:
            m = c.get("measurements", {})
            cp.append(Clip(c["id"], group, groups[group], c["text"], rec["sample_rate"],
                           c["end_frame"] - c["start_frame"], c["start_frame"], c["end_frame"],
                           c["pcm_sha256"], tuple(c.get("conditions", rec.get("conditions", ()))),
                           m.get("character_wpm"), m.get("snr_250hz_db"), m.get("element_jitter_pct"),
                           rec.get("channel", {}).get("render_start_capture_seconds", 0.)))
    # Drop exact audio duplicates from lower-priority partitions, including duplicates with differing labels.
    by_sha = {}
    for c in cp:
        if c.sha not in by_sha or rank[c.split] > rank[by_sha[c.sha]]:
            by_sha[c.sha] = c.split
    eligible = [c for c in cp if by_sha[c.sha] == c.split]
    removed = [c.id for c in cp if by_sha[c.sha] != c.split]
    return eligible, {"sha256": hashlib.sha256(raw).hexdigest(), "counts": dict(Counter(c.split for c in eligible)),
                      "capture_counts": {s: len({c.capture for c in eligible if c.split == s}) for s in rank},
                      "dropped_cross_split_duplicates": removed}


def read_clip(root: Path, clip: Clip):
    path = root / "audio" / f"{clip.id}.wav"
    with wave.open(str(path), "rb") as f:
        observed = (f.getframerate(), f.getnframes(), f.getnchannels(), f.getsampwidth())
        if observed != (clip.rate, clip.frames, 1, 2):
            raise ValueError(f"Unexpected WAV format: {path} {observed}")
        raw = f.readframes(clip.frames)
    if hashlib.sha256(raw).hexdigest() != clip.sha:
        raise ValueError(f"PCM hash mismatch: {path}")
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768


def resample(audio, rate, target_rate):
    if rate == target_rate:
        return audio
    gcd = math.gcd(rate, target_rate)
    return resample_poly(audio, target_rate // gcd, rate // gcd).astype(np.float32, copy=False)


class StreamingResampler:
    """Stateful zero-centered Kaiser polyphase resampling with bounded history.

    Output matches resample_poly's default window and zero boundary padding.
    Non-final writes wait for the last input tap (about 1 ms at CW rates).
    """

    def __init__(self, rate, target_rate):
        divisor = math.gcd(rate, target_rate)
        self.up, self.down = target_rate // divisor, rate // divisor
        m = max(self.up, self.down)
        self.half = 10 * m
        self.kernel = ((self.up * firwin(2 * self.half + 1, 1 / m, window=("kaiser", 5))).astype(np.float32)
                       if m > 1 else None)
        self.origin, self.count, self.emitted = 0, 0, 0
        self.buf = np.empty(0, dtype=np.float32)
        self.finished = False

    def feed(self, audio, *, final=False):
        if self.finished:
            raise RuntimeError("Audio resampler already finalized")
        self.finished = final
        audio = np.asarray(audio, dtype=np.float32)
        if self.kernel is None:
            return audio
        self.buf = np.concatenate((self.buf, audio))
        self.count += len(audio)
        stop = (self.count * self.up + (self.down - 1 if final else self.down - 1 - self.half)) // self.down
        q = np.arange(self.emitted, stop, dtype=np.int64) * self.down
        if not len(q):
            return np.empty(0, dtype=np.float32)
        # Centered Kaiser real taps. Each row uses input indices spanning one polyphase branch.
        lo = (q - self.half + self.up - 1) // self.up
        src = lo[:, None] + np.arange(2 * self.half // self.up + 1)
        i = self.half + q[:, None] - src * self.up
        invalid = (src < 0) | (src >= self.count) | (i < 0) | (i > 2 * self.half)
        taps = self.kernel[np.clip(i, 0, 2 * self.half)]
        samples = self.buf[np.clip(src - self.origin, 0, len(self.buf) - 1)]
        result = np.sum(np.where(invalid, 0, samples * taps), axis=1, dtype=np.float32)
        self.emitted = stop
        last = max(self.origin, min(self.count, (stop * self.down - self.half + self.up - 1) // self.up))
        self.buf = self.buf[last - self.origin:].copy()
        self.origin = last
        return result


def mel_config(profile):
    if profile in OFFSETS:
        profile = "receiver"
    if profile == "warm":
        return MelFrontendConfig(spec_augment=False)
    if profile in {"dual", "loop", "fine", "literal", "keytrack", *SPELLING_PROFILES}:
        from neural_decoder.phase_evidence import PHASE_FEATURES, WIDE_FEATURES
        dims = {"phase": PHASE_FEATURES, "receiver": WIDE_FEATURES, "receiver-future": WIDE_FEATURES,
                "receiver-level": WIDE_FEATURES, "receiver-quiet": WIDE_FEATURES, "context": 344}
        return MelFrontendConfig(sample_rate=8000, n_fft=1480 if profile == "context" else 512,
                                 hop_length=40 if profile == "fine" else 80,
                                 n_mels=dims.get(profile, 264 if profile in {"keytrack", *SPELLING_PROFILES} else 152),
                                 f_min=156.25, f_max=3890.625 if profile in {"receiver","receiver-future","receiver-level","receiver-quiet","phase"} else 1890.625, spec_augment=False, dual_aperture=True)
    if profile == "compact":
        # Native 8 kHz, fine hop from MorseNeural (10 ms after subsampling),
        # and a longer aperture for separating closely spaced narrow CW carriers.
        return MelFrontendConfig(sample_rate=8000, n_fft=256, hop_length=40, n_mels=48,
                                 f_min=180, f_max=1450, spec_augment=False)
    raise ValueError(f"Unknown feature profile: {profile}")


class Features:
    """CPU FFT with the same window, hop, mel bank and padding as CWformer's Torch frontend."""

    def __init__(self, cfg):
        self.cfg = cfg
        if cfg.dual_aperture:
            from neural_decoder.dual_frontend import DualFrontend
            self.dual = DualFrontend(cfg)
            return
        n = cfg.n_fft
        self.window = (0.5 - 0.5 * np.cos((2 * np.pi / n) * np.arange(n))).astype(np.float32)
        self.basis = _create_mel_filterbank(n, cfg.sample_rate, cfg.n_mels, cfg.f_min, cfg.f_max).numpy()

    def __call__(self, audio, rate, *, field=True):
        sr, n, hop = self.cfg.sample_rate, self.cfg.n_fft, self.cfg.hop_length
        audio = resample(audio, rate, sr)
        if field:
            # Keep calibrated receiver gain. Use short margins for crop edges and trailing CTC evidence.
            audio = np.pad(audio, (round(0.16 * sr), round(0.32 * sr)))
        if self.cfg.dual_aperture:
            import torch
            return self.dual(torch.from_numpy(audio)[None])[0][0].numpy()
        padded = np.pad(audio, (n // 2, n // 2))
        frames = np.lib.stride_tricks.sliding_window_view(padded, n)[::hop]
        spec = rfft(frames * self.window)
        power = spec.real ** 2 + spec.imag ** 2
        # einsum avoids starting a threaded BLAS GEMM for every short capture.
        return np.log(np.einsum("tf,mf->tm", power, self.basis) + 1e-6)


def cache_field(path, clips, profile, output, metadata, workers=6):
    """A contiguous float16 frame store with a provenance-keyed sidecar."""
    from filelock import FileLock
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / "features.lock")):
        return _load_or_build_features(path, clips, profile, output, metadata, workers)


def _load_or_build_features(path, clips, profile, output, metadata, workers):
    cfg = mel_config(profile)
    front = Features(cfg)
    clip_ids = [c.id for c in clips]
    shared_grid = {"loop": "dual", "literal": "dual", "keycode": "keytrack", "pcen": "keytrack",
                     "rhythm": "keytrack", "interctc": "keytrack", "receiver-future": "receiver",
                     "receiver-level": "receiver", "receiver-quiet": "receiver",
                     **{p: "receiver" for p in OFFSETS}}
    identity = {"format": 1, "catalog": metadata["sha256"],
                "profile": shared_grid.get(profile, profile), "ids": clip_ids}
    sidecar, array = output / "index.json", output / "features.npy"
    if sidecar.exists() and array.exists():
        stored = json.loads(sidecar.read_text())
        if stored["identity"] == identity:
            return np.load(array, mmap_mode="r"), stored["spans"]
        raise ValueError(f"Cache identity changed, choose another directory: {output}")
    lengths = [(math.ceil(c.frames * cfg.sample_rate / c.rate) + round(0.16 * cfg.sample_rate)
                + round(0.32 * cfg.sample_rate)) // cfg.hop_length + 1 for c in clips]
    temp_array = output / "features.partial.npy"
    store = np.lib.format.open_memmap(temp_array, mode="w+", dtype=np.float16,
                                     shape=(sum(lengths), cfg.n_mels))
    spans = []
    offset = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, f in enumerate(pool.map(lambda c: front(read_clip(path.parent, c), c.rate), clips)):
            count = f.shape[0]
            if count != lengths[i]:
                raise RuntimeError(f"Wrong feature length for {clips[i].id}")
            store[offset:offset + count] = f
            spans.append((offset, count))
            offset += count
    store.flush()
    del store
    temp_array.replace(array)
    temp_index = output / "index.partial"
    temp_index.write_text(json.dumps({"identity": identity, "spans": spans}), encoding="utf-8")
    temp_index.replace(sidecar)
    return np.load(array, mmap_mode="r"), spans
