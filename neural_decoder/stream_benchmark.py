"""Evaluate the deployed passage decoder, including its automatic boundaries."""

import argparse
import atexit
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import soundfile as sf
import torch

from neural_decoder.field_data import catalog, read_clip, StreamingResampler
from neural_decoder.listen_field import decoding_options, live_decoder
from neural_decoder.field_eval import score
from neural_decoder.listen_fusion import MorseDecode, PassageDecoder
from neural_decoder.select_field import digest
from neural_decoder.train_field import load_model, normalize, distance


def setup(checkpoint, repo, value, mode, threads, focus_mix, chunk_ms, prior_path):
    global model, classic, settings
    torch.set_num_threads(threads)
    model = load_model(checkpoint, torch.device("cpu"))
    classic = MorseDecode(repo) if mode in ("adaptive", "fusion") else None
    if classic is not None:
        settings = dict(threshold=value, adaptive=mode == "adaptive", focus_mix=focus_mix, chunk_ms=chunk_ms)
        atexit.register(classic.close)
    elif mode == "packaged":
        settings = dict(chunk_ms=chunk_ms, **decoding_options(model))
    else:
        from neural_decoder.text_prior import load_prior

        settings = dict(
            beam=5 if mode == "lm" else value,
            focus_mix=focus_mix,
            chunk_ms=chunk_ms,
            prior=load_prior(prior_path) if prior_path else None,
            prior_weight=value if mode == "lm" else 0.0,
        )


def decode(audio, rate):
    if classic is None:
        decoder = live_decoder(model, seeded_crop=True, **settings)
        resampler = StreamingResampler(rate, model.config.mel.sample_rate)
    else:
        decoder = PassageDecoder(model, classic, rate=rate, **settings)
    n = round(rate * settings["chunk_ms"] / 1000)
    finalized, times, finishes = [], [], []
    tentative = ""
    for i in range(0, len(audio), n):
        start = time.perf_counter()
        chunk = audio[i : i + n]
        partial = decoder.feed(resampler.feed(chunk) if classic is None else chunk)
        tentative += partial
        if classic is not None and decoder.at_boundary(partial):
            finalized.append(decoder.finish())
            decoder.reset()
            finishes.append(min(i + n, len(audio)) / rate)
        times.append(time.perf_counter() - start)
    start = time.perf_counter()
    if classic is None:
        tail = decoder.feed(resampler.feed(np.empty(0, np.float32), final=True)) + decoder.flush()
        finalized.append(tentative + tail)
    elif decoder.samples:
        finalized.append(decoder.finish())
    last_ms = 1000 * (time.perf_counter() - start)
    return dict(
        text=" ".join(filter(None, finalized)),
        partial=tentative,
        endpoints=finishes,
        chunk_ms=(np.asarray(times) * 1000).tolist(),
        finish_ms=last_ms,
        seconds=len(audio) / rate,
    )


def one(item):
    clip, root = item
    return dict(id=clip.id, **decode(read_clip(root, clip), clip.rate))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--selection", type=Path)
    src.add_argument(
        "--checkpoint", type=Path, help="Run the release checkpoint with its saved search settings"
    )
    p.add_argument("--catalog", type=Path, required=True)
    p.add_argument("--split", default="test", choices=["valid", "test", "original_holdout"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--morsedecode", type=Path, default=Path.home() / "MorseDecode")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--chunk-ms", type=int, default=120)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--limit", type=int)
    p.add_argument("--ensemble", action="store_true", help="Use optional MorseDecode-assisted finalization")
    p.add_argument("--negatives", action="store_true")
    p.add_argument(
        "--conversations", action="store_true", help="Score continuous streams assembled from held-out turns"
    )
    p.add_argument(
        "--w1aw", type=Path, help="Also score the two published ARRL prefix fixtures from MorseDecode"
    )
    args = p.parse_args()
    clips, meta = catalog(args.catalog)
    if args.selection:
        selection = json.loads(args.selection.read_bytes())
        r = selection["ensemble" if args.ensemble else "neural"]
        if meta["sha256"] != selection["catalog"] or digest(Path(r["path"])) != r["sha256"]:
            raise ValueError("Frozen model or catalog has changed")
        if r.get("text_prior") and digest(Path(r["text_prior"])) != r["prior_sha256"]:
            raise ValueError("Frozen neural text prior has changed")
    else:
        if args.ensemble:
            p.error("Pass the validation selection for the ensemble's calibrated threshold")
        r = dict(path=str(args.checkpoint), mode="packaged", value=None, sha256=digest(args.checkpoint))
    if (
        args.chunk_ms < 1
        or args.threads < 1
        or args.workers < 1
        or (args.limit is not None and args.limit < 1)
    ):
        p.error("Chunk size, thread and worker counts must be positive")
    clips = [c for c in clips if c.split == args.split]
    conversation_pool = [c for c in clips if 1.5 <= c.frames / c.rate <= 9]
    if args.limit:
        clips = [clips[i] for i in np.linspace(0, len(clips) - 1, min(args.limit, len(clips)), dtype=int)]
    init = (
        r["path"],
        args.morsedecode,
        r["value"],
        r["mode"],
        args.threads,
        r.get("focus_mix", 0.0),
        args.chunk_ms,
        r.get("text_prior"),
    )
    jobs = [(c, args.catalog.parent) for c in clips]
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers, initializer=setup, initargs=init) as pool:
            rows = list(pool.map(one, jobs, chunksize=4))
    else:
        setup(*init)
        rows = list(map(one, jobs))
    times = np.concatenate([r["chunk_ms"] for r in rows])
    report = dict(
        scores=score(clips, {r["id"]: r["text"] for r in rows}),
        checkpoint_sha256=r["sha256"],
        catalog_sha256=meta["sha256"],
        split=args.split,
        clips=len(rows),
        workers=args.workers,
        threads=args.threads,
        chunk_ms=args.chunk_ms,
        chunks=len(times),
        chunk_ms_percentiles=np.percentile(times, [50, 95, 99]).tolist(),
        overruns=int((times > args.chunk_ms).sum()),
        finish_ms_p95=float(np.percentile([r["finish_ms"] for r in rows], 95)),
        compute_rtf=float(
            (times.sum() + sum(r["finish_ms"] for r in rows)) / (1000 * sum(r["seconds"] for r in rows))
        ),
        audio_seconds=sum(r["seconds"] for r in rows),
        boundaries=sum(len(r["endpoints"]) for r in rows),
    )
    if (args.negatives or args.w1aw or args.conversations) and args.workers > 1:
        setup(*init)
    if args.conversations:
        rng = np.random.default_rng(178213)
        order = rng.permutation(len(conversation_pool))[:72]
        sessions = []
        for start in range(0, len(order), 12):
            turns = [conversation_pool[i] for i in order[start : start + 12]]
            segments = []
            for clip in turns:
                if clip.rate != 8000:
                    raise ValueError("Conversation fixtures require the native 8 kHz field corpus")
                if segments:
                    segments.append(np.zeros(round(8000 * rng.uniform(0.45, 1.25)), np.float32))
                segments.append(read_clip(args.catalog.parent, clip))
            result = decode(np.concatenate(segments), 8000)
            reference = normalize(" ".join(c.text for c in turns))
            sessions.append(
                dict(
                    turns=[c.id for c in turns],
                    seconds=result["seconds"],
                    characters=len(reference),
                    edits=distance(reference, normalize(result["text"])),
                )
            )
        chars = sum(s["characters"] for s in sessions)
        edits = sum(s["edits"] for s in sessions)
        report["conversations"] = dict(
            sessions=sessions, edits=edits, characters=chars, cer=edits / chars if chars else None
        )
    if args.negatives:
        rng = np.random.default_rng(289103)
        rate = model.config.mel.sample_rate
        t = np.arange(30 * rate) / rate
        noise = rng.normal(0, 0.03, len(t))
        impulses = noise.copy()
        impulses[:: round(0.39 * rate)] += 0.7
        cases = {
            "silence": 0 * t,
            "noise": noise,
            "carrier": noise + 0.15 * np.sin(2 * np.pi * 711 * t),
            "impulsive": impulses,
        }
        report["negative_30s"] = {
            name: normalize(decode(x.astype(np.float32), rate)["text"]) for name, x in cases.items()
        }
    if args.w1aw:
        report["w1aw"] = []
        for code, speed, seconds, words in [("260204", 15, 94.358, 27), ("260217", 20, 90.982, 31)]:
            ref = normalize(
                " ".join((args.w1aw / (code + ".txt")).read_text(encoding="utf8").split()[:words])
            )
            with sf.SoundFile(args.w1aw / (code + ".mp3")) as f:
                rate = f.samplerate
                wave = f.read(round(rate * seconds), dtype="float32")
            t = np.arange(len(wave)) / rate
            gain = 1 - 0.91 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.47 * t)) ** 3
            for tag, x in [
                ("original", wave),
                ("fade-noise", 0.45 * wave * gain + 0.11 * np.random.default_rng(speed).normal(size=len(t))),
            ]:
                row = decode(x.astype(np.float32), rate)
                report["w1aw"].append(
                    dict(
                        code=code,
                        condition=tag,
                        characters=len(ref),
                        edits=distance(ref, normalize(row["text"])),
                        endpoints=len(row["endpoints"]),
                    )
                )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    args.out.with_suffix(".jsonl").write_text(
        "".join(json.dumps({k: v for k, v in r.items() if k != "chunk_ms"}) + "\n" for r in rows),
        encoding="utf8",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
