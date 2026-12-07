"""Benchmark a frozen field model or score predictions on identical corpus partitions."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import time

import numpy as np
import torch

from neural_decoder.field_data import Features, catalog, decode_token, read_clip, resample
from neural_decoder.listen_field import OnlineCW, PrefixCTC, adjust_scores, decoding_options
from neural_decoder.train_field import distance, greedy, load_model, normalize, pack


def tags(c):
    wpm = c.wpm
    snr = c.snr
    if wpm is not None:
        yield "wpm <=20" if wpm <= 20 else "wpm 20-35" if wpm <= 35 else "wpm 35-45" if wpm <= 45 else "wpm >45"
    if snr is not None:
        yield "snr <=5" if snr <= 5 else "snr 5-10" if snr <= 10 else "snr >10"
    if c.jitter is not None and c.jitter > 10:
        yield "element jitter >10%"
    for condition in ("added-noise", "adjacent-station", "uneven-tempo-noise"):
        if condition in c.tags:
            yield condition
    for tag in c.tags:
        if "qrm" in tag.lower():
            yield "QRM tagged"
            break


def score(clips, guesses):
    rows = defaultdict(lambda: dict(edits=0, characters=0, symbol_edits=0, symbols=0, exact=0, clips=0))
    for c in clips:
        a, b = normalize(c.text), normalize(guesses[c.id])
        aa, bb = re.findall(r"<[A-Z]+>|[^ ]", a), re.findall(r"<[A-Z]+>|[^ ]", b)
        e, s = distance(a, b), distance(aa, bb)
        for name in ("all", *tags(c)):
            r = rows[name]
            r["edits"] += e
            r["characters"] += len(a)
            r["symbol_edits"] += s
            r["symbols"] += len(aa)
            r["exact"] += a == b
            r["clips"] += 1
    return {k: v | {"cer": v["edits"] / v["characters"] if v["characters"] else None,
                    "ser": v["symbol_edits"] / v["symbols"] if v["symbols"] else None}
            for k, v in rows.items()}


@torch.inference_mode()
def batched_scores(catalog_path, clips, model, *, max_batch=20, max_frames=6000, focus_mix=0.):
    front = Features(model.config.mel)
    device = next(model.parameters()).device
    sr, hop = front.cfg.sample_rate, front.cfg.hop_length
    clips = sorted(clips, key=lambda c: c.frames / c.rate)
    start = 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        while start < len(clips):
            end = start + 1
            while end < len(clips) and end - start < max_batch and (
                    end - start + 1) * ((clips[end].frames / clips[end].rate + 0.48) * sr / hop + 1) <= max_frames:
                end += 1
            examples = clips[start:end]
            def infer(view):
                def features(c):
                    audio = read_clip(catalog_path.parent, c)
                    if view:
                        from neural_decoder.tracking_filter import focused_audio
                        audio = focused_audio(resample(audio, c.rate, sr), sr)
                        return front(audio, sr)
                    return front(audio, c.rate)
                rows = [(f, [], c.id) for f, c in zip(pool.map(features, examples), examples)]
                x, lengths, _, _ = pack(rows, align=16)
                feature_lengths = torch.tensor([len(r[0]) for r in rows], device=device)
                outputs = model.forward_features(x.to(device), feature_lengths)[0].transpose(0, 1).cpu().numpy()
                return outputs, lengths
            outputs, lengths = infer(False)
            if focus_mix:
                from neural_decoder.tracking_filter import combine
                focused, _ = infer(True)
                outputs = combine(outputs, focused, focus_mix)
            for clip, probs, n in zip(examples, outputs, lengths):
                yield clip.id, probs[:n].copy()
            start = end


def transcribe(scores, model, beam, blank_bias=0.0, space_bias=0.0, prior=None, prior_weight=0.):
    sr, hop = model.config.mel.sample_rate, model.config.mel.hop_length
    probs = adjust_scores(scores, blank_bias, space_bias)
    if beam == 1:
        return greedy(probs.argmax(-1))
    decoder = PrefixCTC(beam, max(1, round(330 / (2000 * hop / sr))), prior, prior_weight)
    return "".join(decode_token(tok) for tok in decoder.feed(probs) + decoder.flush())


def batch(catalog_path, clips, model, beam, *, blank_bias=0.0, space_bias=0.0, prior=None, prior_weight=0.):
    return {id_: transcribe(p, model, beam, blank_bias, space_bias, prior, prior_weight)
            for id_, p in batched_scores(catalog_path, clips, model)}


def streaming(catalog_path, clips, model, beam, chunk_ms, *, blank_bias=0.0, space_bias=0.0, prior=None, prior_weight=0.):
    guessed, times = {}, []
    audio_seconds = 0.0
    for clip in clips:
        decoder = OnlineCW(model, chunk_ms, beam, seeded_crop=True, blank_bias=blank_bias, space_bias=space_bias,
                           prior=prior, prior_weight=prior_weight)
        sr = decoder.cfg.sample_rate
        audio = resample(read_clip(catalog_path.parent, clip), clip.rate, sr)
        audio_seconds += len(audio) / sr
        text = []
        for i in range(0, len(audio), decoder.n):
            start = time.perf_counter()
            text.append(decoder.feed(audio[i:i + decoder.n]))
            times.append(time.perf_counter() - start)
        text.append(decoder.flush())
        guessed[clip.id] = "".join(text)
    p50, p95, p99 = np.percentile(times, [50, 95, 99])
    return guessed, {"audio_seconds": audio_seconds, "chunks": len(times), "chunk_ms": chunk_ms,
                     "compute_p50_ms": 1000 * p50, "compute_p95_ms": 1000 * p95,
                     "compute_p99_ms": 1000 * p99, "compute_load": sum(times) / audio_seconds,
                     "deadline_misses": sum(t * 1000 > chunk_ms for t in times),
                     "timing_excludes": "file I/O, input resampling, final flush and acoustic decision delay"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog", type=Path, required=True)
    p.add_argument("--split", choices=("valid", "test", "original_holdout"), default="valid")
    p.add_argument("--challenge", type=Path, help="Score this split's generated stress manifest")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", type=Path)
    src.add_argument("--predictions", type=Path)
    p.add_argument("--write-predictions", type=Path)
    p.add_argument("--report", type=Path)
    p.add_argument("--stream", action="store_true")
    p.add_argument("--beam", type=int)
    p.add_argument("--text-prior", type=Path)
    p.add_argument("--prior-weight", type=float)
    p.add_argument("--blank-bias", type=float, default=0.0)
    p.add_argument("--space-bias", type=float, default=0.0)
    p.add_argument("--chunk-ms", type=int, default=120)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--limit", type=int, help="Deterministically subsample equally spaced clip indices for timing only")
    args = p.parse_args()
    if min(args.beam if args.beam is not None else 1, args.chunk_ms, args.threads) < 1 or (args.limit is not None and args.limit < 1):
        p.error("Beam, chunk size, threads and clip limit must be positive")
    torch.set_num_threads(args.threads)
    clips, meta = catalog(args.catalog)
    clips = [c for c in clips if c.split == args.split]
    source = args.catalog
    if args.challenge:
        from neural_decoder.field_challenge import load_challenge
        clips, _ = load_challenge(args.challenge, meta["sha256"], args.split)
        source = args.challenge
    if args.limit is not None:
        idx = np.linspace(0, len(clips) - 1, min(len(clips), args.limit), dtype=int)
        clips = [clips[i] for i in idx]
    elapsed = time.perf_counter()
    performance = None
    if args.checkpoint:
        model = load_model(args.checkpoint, torch.device(args.device))
        opts = dict(blank_bias=args.blank_bias, space_bias=args.space_bias)
        opts.update(decoding_options(model, args.beam, args.text_prior, args.prior_weight))
        args.beam = opts.pop("beam")
        if args.stream:
            guesses, performance = streaming(source, clips, model, args.beam, args.chunk_ms, **opts)
        else:
            guesses = batch(source, clips, model, args.beam, **opts)
    else:
        guesses = {}
        for line in args.predictions.read_text(encoding="utf-8-sig").splitlines():
            rec = json.loads(line)
            if rec["id"] in guesses:
                raise ValueError(f"Duplicate prediction {rec['id']}")
            guesses[rec["id"]] = rec["text"]
        missing = {c.id for c in clips} - guesses.keys()
        if missing:
            raise ValueError(f"Missing {len(missing)} clip predictions")
    report = {"split": args.split, "catalog": meta, "challenge": str(args.challenge) if args.challenge else None, "input": str(args.checkpoint or args.predictions),
              "mode": "stream" if args.stream else "batch" if args.checkpoint else "provided",
              "beam": args.beam, "blank_bias": args.blank_bias, "space_bias": args.space_bias,
              "device": args.device, "threads": args.threads,
              "wall_seconds": time.perf_counter() - elapsed, "score": score(clips, guesses)}
    if performance:
        report["performance"] = performance
    if args.write_predictions:
        args.write_predictions.write_text("".join(json.dumps({"id": c.id, "text": guesses[c.id]}) + "\n"
                                                  for c in clips), encoding="utf-8")
    result = json.dumps(report, indent=2)
    if args.report:
        args.report.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
