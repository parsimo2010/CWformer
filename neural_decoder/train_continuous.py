"""Matched wide-receiver continuations with transcript loss on known portions of real conversations."""

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from filelock import FileLock

from neural_decoder.checkpoint_io import load_checkpoint
from neural_decoder.character_risk import (
    cold_example,
    gap_variants,
    optional_indices,
    string_risk,
)
from neural_decoder.continuous_training import (
    BENCH,
    CONVERSATIONS,
    ReviewedIntervals,
    acoustic_example,
    partial_ctc,
)
from neural_decoder.field_data import Features, encode_reference
from neural_decoder.hybrid_audio import HybridAudio
from neural_decoder.mark_targets import MarkTargets, guided_loss
from neural_decoder.rf_pairs import sha256
from neural_decoder.sender_timing import SenderTimings
from neural_decoder.train_field import (
    Field,
    MovingAverage,
    checkpoint,
    make_model,
    pack,
)
from neural_decoder.weak_signal import waveform


def train(args):
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    prior = load_checkpoint(args.resume or args.init)
    local_study = args.arm in ("expanded", "spliced", "future")
    expected_source = "receiver" if local_study and not args.resume else args.profile
    if prior["profile"] != expected_source:
        raise ValueError(
            "Continuous training requires the registered wide acoustic receiver"
        )
    model = make_model(args.profile, prior["model_state_dict"]).to(device)
    if device.type == "cuda" and torch.version.hip:
        model.to(memory_format=torch.channels_last)
        for layer in model.encoder.layers:
            layer.conv.depthwise_nhwc = True
    parameters = model.parameters()
    if args.arm == "future":
        parameters = [
            {
                "params": [
                    p
                    for k, p in model.named_parameters()
                    if not k.startswith("future_context.")
                ]
            },
            {"params": model.future_context.parameters(), "lr_scale": 5},
        ]
    opt = torch.optim.AdamW(
        parameters, lr=args.lr, weight_decay=0.01, foreach=device.type == "cuda"
    )
    average = MovingAverage(model, 0.991, prior["ema"] if args.resume else None)
    start, usage = 0, Counter()
    args.parent_sha256 = sha256(args.init)
    risk_study = args.arm in ("mixed", "spacing", "risk")
    uncertain = set()
    refs = [
        BENCH / (f + ".json")
        for f in (
            "new-20m-train",
            "new-20m-remaining",
            "new-40m-train",
            "contest-reference",
            "contest-sources",
        )
    ]
    refs.extend(
        [
            CONVERSATIONS / "train.json",
            CONVERSATIONS / "sources.json",
            CONVERSATIONS / "protocol.md",
            args.catalog,
            args.marks,
        ]
    )
    if risk_study:
        experiment = Path("benchmarks/greedy-risk")
        refs.extend(
            experiment / name
            for name in ("protocol.md", "tempo-amendment.md", "keying-tempo-audit.json")
        )
        if args.arm in ("spacing", "risk"):
            gap_file = experiment / "training-gaps.json"
            gaps = json.loads(gap_file.read_bytes())
            if (
                gaps["manifest"] != sha256(CONVERSATIONS / "train.json")
                or not gaps["uncertain"]
            ):
                raise ValueError(
                    "Uncertain internal gaps require reviewed training audio"
                )
            uncertain = {tuple(g) for g in gaps["uncertain"]}
            refs.append(gap_file)
    if local_study:
        experiment = Path("benchmarks/local-carriers")
        refs.extend(
            experiment / p
            for p in (
                "acoustic-study.md",
                "new-20m-train.json",
                "new-40m-train.json",
                "splice-audit.json",
            )
        )
    args.reference_sha256 = {p.as_posix(): sha256(p) for p in refs}
    if args.resume:
        old = prior["args"]
        for name in ("arm", "seed", "steps", "parent_sha256", "reference_sha256", "lr"):
            if old[name] != getattr(args, name):
                raise ValueError(f"Resume changed {name}")
        opt.load_state_dict(prior["optimizer"])
        torch.set_rng_state(prior["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(prior["cuda_rng"])
        start = prior["step"]
        usage.update(prior["validation"]["training_usage"])
    del prior
    reviewed = ReviewedIntervals(additional=local_study)
    field = Field(args.catalog, args.profile, args.cache, 3, capture_balance=0.48)
    args.catalog_sha256 = field.meta["sha256"]
    front = Features(model.config.mel)
    if (model.config.mel.sample_rate, model.config.mel.hop_length) != (8000, 80):
        raise ValueError("Measured CTC windows require the 8 kHz / 10 ms feature grid")
    hybrid = HybridAudio(
        args.catalog.parent,
        field.clips,
        Path("recordings"),
        extended=True,
        preserve_keying=risk_study or local_study,
    )
    marks = MarkTargets(args.marks, field)
    hybrid.marks = marks.rows
    timing = SenderTimings(field.clips, marks.rows)
    splices = None
    if args.arm in ("spliced", "future"):
        from neural_decoder.keyed_splices import KeyedSplices

        splices = KeyedSplices(
            args.catalog.parent, field.clips, marks.rows, hybrid.noise
        )
    print(
        json.dumps(
            dict(
                arm=args.arm,
                start=start,
                source_counts=reviewed.counts,
                initial=args.parent_sha256,
                negative_examples=len(reviewed.quiet),
            )
        ),
        flush=True,
    )
    clock = time.perf_counter()
    losses = []
    for step in range(start + 1, args.steps + 1):
        # Key sampling to update number so all three arms see identical data.
        rng = np.random.default_rng([args.seed, step])
        kind = rng.choice(
            ["reviewed", "field", "synthetic", "hybrid"], p=[0.50, 0.25, 0.12, 0.13]
        )
        samples = []
        alternatives = []
        if kind == "reviewed":
            for i in range(3):
                part = reviewed.draw(rng)
                history = round(rng.uniform(2, 8) * 8000)
                variant_rng = np.random.default_rng([args.seed, step, i, 1])
                if (risk_study or local_study) and variant_rng.random() < (
                    0.25 if local_study else 0.5
                ):
                    sample = cold_example(part, front)
                    usage["reviewed_cold_start"] += 1
                else:
                    sample = acoustic_example(
                        part, front, 0 if args.arm == "crop" else history
                    )
                if risk_study:
                    optional = optional_indices(part, uncertain, variant_rng)
                    alternatives.append(gap_variants(part.tokens, optional))
                    usage["marginalized_internal_joins"] += len(optional)
                samples.append(sample)
                usage["reviewed:" + part.source] += 1
                if local_study and part.path.is_relative_to(
                    Path("runs/local-carriers")
                ):
                    usage["additional_receiver:" + part.source] += 1
                usage["verified_keyed"] += len(part.ends)
                usage["real_history_frames"] += max(0, sample[2][0] - 10)
            rows = [(r[0], [], "") for r in samples]
            x = pack(rows, align=96)[0]
        else:
            if kind == "field":
                rows, shape, _ = field.train_batch(rng, 12, 2048, pair_rate=0.20)
            else:
                rows = []
                shape = 672
                splice_batch = (
                    kind == "hybrid"
                    and splices is not None
                    and np.random.default_rng([args.seed, step, 936]).random() < 0.5
                )
                for seed in rng.integers(0, 2**62, 3):
                    if splice_batch:
                        wave, label, info = splices.waveform(int(seed))
                        rows.append(
                            (
                                front(wave, 8000, field=False),
                                encode_reference(label, extended=True),
                                label,
                            )
                        )
                        usage["spliced_waves"] += 1
                        usage["spliced_keyed"] += len(info["keys"])
                        usage["spliced_two_senders"] += (
                            len({k["source"] for k in info["keys"]}) > 1
                        )
                        usage["spliced_qrm"] += info["qrm"] is not None
                    elif kind == "hybrid":
                        rows.append(
                            hybrid.example(
                                int(seed), front, 6.69, stress=True, balance_tempo=True
                            )
                        )
                    else:
                        wave, label, _ = waveform(
                            int(seed), 6.69, hybrid.noise, extended=True, timings=timing
                        )
                        rows.append(
                            (
                                front(wave, 8000, field=False),
                                encode_reference(label, synthetic=True, extended=True),
                                label,
                            )
                        )
            x, lengths, target, counts = pack(rows, pad_to=shape)
        usage[str(kind)] += 1
        progress = max(0, step - 160) / max(1, args.steps - 160)
        lr = (
            args.lr
            * min(1, step / 160)
            * (0.15 + 0.85 * (1 + math.cos(math.pi * progress)) / 2)
        )
        for g in opt.param_groups:
            g["lr"] = lr * g.get("lr_scale", 1)
        opt.zero_grad(set_to_none=True)
        model.train()
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            feature_lengths = (
                torch.tensor([len(r[0]) for r in rows], device=device)
                if local_study
                else None
            )
            scores = model.forward_features(x.to(device), feature_lengths)[0]
        if samples:
            loss = partial_ctc(scores, samples, alternatives or None)
            if args.arm == "context-marks":
                guides = [
                    (i, tok, end) for i, r in enumerate(samples) for end, tok in r[3]
                ]
                if guides:
                    limits = [(len(r[0]) + 1) // 2 for r in samples]
                    loss = loss + 0.22 * guided_loss(scores, guides, limits)
        else:
            loss = F.ctc_loss(
                scores.float(), target.to(device), lengths, counts, reduction="sum"
            ) / max(1, sum(counts))
            if args.arm == "risk":
                risk = string_risk(
                    scores,
                    lengths,
                    [r[1] for r in rows],
                    np.random.default_rng([args.seed, step, 2]),
                )
                loss = loss + 0.25 * risk
                usage["expected_edit_batches"] += 1
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            3.0,
            error_if_nonfinite=True,
            foreach=device.type == "cuda",
        )
        opt.step()
        average.update()
        losses.append(float(loss.detach()))
        if step % 25 == 0 or step == start + 1:
            print(
                json.dumps(
                    dict(
                        step=step,
                        kind=str(kind),
                        loss=np.mean(losses),
                        lr=lr,
                        steps_per_second=len(losses)
                        / max(1e-6, time.perf_counter() - clock),
                    )
                ),
                flush=True,
            )
            clock = time.perf_counter()
            losses.clear()
        if step % 1500 == 0 or step == args.steps:
            with average.apply():
                checkpoint(
                    args.out / f"ema-{step}.pt",
                    model,
                    args,
                    step,
                    {"training_usage": dict(usage)},
                )
        if step % 300 == 0 or step == args.steps:
            checkpoint(
                args.out / "last.pt",
                model,
                args,
                step,
                {"training_usage": dict(usage)},
                optimizer=opt,
                rng=rng,
                ema=average,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--arm",
        choices=(
            "crop",
            "context",
            "context-marks",
            "mixed",
            "spacing",
            "risk",
            "expanded",
            "spliced",
            "future",
        ),
        required=True,
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--catalog", type=Path, default=Path("data/morsedecode-cw/corpus.json")
    )
    p.add_argument("--marks", type=Path, default=Path("runs/v3-marks.json"))
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument(
        "--init",
        type=Path,
        default=Path("runs/receiver-views/trials/receiver-wide/best.pt"),
    )
    p.add_argument("--resume", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", type=int, default=4500)
    p.add_argument("--seed", type=int, default=921703)
    p.add_argument("--lr", type=float, default=0.000018)
    args = p.parse_args()
    args.profile = "receiver-future" if args.arm == "future" else "receiver"
    args.out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.out / "training.lock"), timeout=0):
        train(args)


if __name__ == "__main__":
    main()
