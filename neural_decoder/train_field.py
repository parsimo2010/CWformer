"""Train a streaming CWformer on capture-isolated real clips plus synthetic replay."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from functools import lru_cache
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from config import create_default_config
from morse_generator import generate_sample, generate_text
from qso_corpus import QSOCorpusGenerator
from neural_decoder.conformer import ConformerConfig
from neural_decoder.cwformer import CWFormer, CWFormerConfig
from neural_decoder.field_data import (Features, cache_field, catalog, decode_token,
                                       encode_reference, mel_config)


def make_model(profile, weights=None):
    mel = mel_config(profile)
    if profile == "warm":
        encoder = ConformerConfig(max_cache_len=250, dropout=0.06)
        channels = 256
    else:
        encoder = ConformerConfig(d_model=128, d_ff=384, n_heads=4, n_layers=6,
                                  conv_kernel=49, max_cache_len=192, dropout=0.08)
        channels = 48
    model = CWFormer(CWFormerConfig(mel=mel, conformer=encoder, subsample_channels=channels,
                                   subsample_dropout=0.05, num_classes=53))
    if weights is not None:
        weights = dict(weights)
        if weights["ctc_head.weight"].shape[0] == 52:
            # Keep the release's logits and initialize the new literal hyphen conservatively.
            weights["ctc_head.weight"] = torch.cat((weights["ctc_head.weight"],
                                                   torch.zeros_like(weights["ctc_head.weight"][:1])))
            weights["ctc_head.bias"] = torch.cat((weights["ctc_head.bias"],
                                                 weights["ctc_head.bias"].new_tensor([-8.])))
        model.load_state_dict(weights, strict=True)
    return model


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return make_model(checkpoint.get("profile", "warm"), checkpoint["model_state_dict"]).to(device).eval()


def normalize(text):
    # Match MorseDecode's public scorer, including spaces and prosign expansion.
    return " ".join(text.upper().split()).replace("=", "<BT>").replace("+", "<AR>")


def distance(a, b):
    if a == b:
        return 0
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(new[-1] + 1, row[j] + 1, row[j - 1] + (x != y)))
        row = new
    return row[-1]


def greedy(ids):
    return "".join(decode_token(t) for i, t in enumerate(ids) if t and (i == 0 or t != ids[i - 1])).strip()


def pack(rows, rng=None, align=1, pad_to=None):
    lengths = [len(x) for x, _, _ in rows]
    target = [y for _, y, _ in rows]
    t = pad_to if pad_to is not None else align * math.ceil(max(lengths) / align)
    if t < max(lengths):
        raise ValueError("Requested padding would truncate a labelled sequence")
    data = np.full((len(rows), t, rows[0][0].shape[1]), np.log(1e-6), dtype=np.float32)
    for buf, (x, _, _), n in zip(data, rows, lengths):
        buf[:n] = x
        if rng is not None:
            # Simulate gain changes without erasing narrowband signal or complete Morse elements.
            np.maximum(buf[:n] + rng.uniform(-1.7, 1.0), np.log(1e-6), out=buf[:n])
    available = [(n + 1) // 2 for n in lengths]
    for y, n, (_, _, label) in zip(target, available, rows):
        if len(y) + sum(a == b for a, b in zip(y, y[1:])) > n:
            raise ValueError(f"CTC target cannot fit in {n} frames: {label!r}")
    return (torch.from_numpy(data), available,
            torch.tensor([tok for y in target for tok in y], dtype=torch.long), [len(y) for y in target])


class Field:
    def __init__(self, path, profile, directory, workers, capture_balance=0.0):
        self.clips, self.meta = catalog(path)
        self.clips = [c for c in self.clips if c.split in {"train", "valid"}]
        self.feature, self.span = cache_field(path, self.clips, profile, directory, self.meta, workers)
        self.targets = [encode_reference(c.text) for c in self.clips]
        self.train_ids = np.array([i for i, c in enumerate(self.clips) if c.split == "train"])
        self.valid_ids = np.array([i for i, c in enumerate(self.clips) if c.split == "valid"])
        self.train_lengths = np.array([self.span[i][1] for i in self.train_ids])
        # Balance some of the many 1-word contest slices with longer and difficult material.
        self.weights = np.array([min(2.4, max(0.50, (self.span[i][1] / 320) ** 0.45))
                                 * (1.5 if (self.clips[i].snr is not None and self.clips[i].snr < 10)
                                    or (self.clips[i].wpm is not None and self.clips[i].wpm < 16) else 1.0)
                                 for i in self.train_ids])
        if capture_balance:
            groups = [self.clips[i].capture for i in self.train_ids]
            counts = {group: groups.count(group) for group in set(groups)}
            balance = np.array([(max(counts.values()) / counts[g]) ** capture_balance for g in groups])
            self.weights *= np.minimum(4.0, balance)

    def row(self, i):
        offset, count = self.span[i]
        return self.feature[offset:offset + count], self.targets[i], self.clips[i].text

    def train_batch(self, rng, batch, max_frames, pair_rate=0.0):
        anchor = rng.choice(len(self.train_ids), p=self.weights / self.weights.sum())
        length = min(max_frames, self.train_lengths[anchor])
        # A finite shape set allows MIOpen/hipBLASLt to reuse selected kernels instead
        # of re-initializing nearly every new (batch, time) combination on WSL.
        shape = frame_bucket(length, max_frames)
        mask = ((self.train_lengths >= max(1, shape * 0.50)) & (self.train_lengths <= shape))
        choices = np.flatnonzero(mask)
        if not len(choices):
            raise RuntimeError("No examples fit max frames per sample")
        weights = self.weights[choices]
        count = max(1, min(batch, max_frames // shape))
        ids = rng.choice(choices, size=count, p=weights / weights.sum(), replace=len(choices) < count)
        rows = [self.row(i) for i in self.train_ids[ids]]
        clip_ids = [self.clips[i].id for i in self.train_ids[ids]]
        if pair_rate:
            for j, (f, y, txt) in enumerate(rows):
                if rng.random() >= pair_rate:
                    continue
                candidates = np.flatnonzero((self.train_lengths <= shape - len(f)) & (self.train_lengths >= 65))
                if len(candidates):
                    second = rng.choice(candidates)
                    f2, y2, txt2 = self.row(self.train_ids[second])
                    rows[j] = (np.concatenate((f, f2)), y[:-1] + y2, txt + " " + txt2)
                    clip_ids[j] = None  # Teacher has not seen the composed waveform.
        return rows, shape, clip_ids


def frame_bucket(length, limit):
    return min(x for x in (96, 160, 240, 336, 480, 672, 960, 1440, 2048, 3072, 4096, limit)
               if length <= x <= limit)


@lru_cache(maxsize=2)
def replay_frontend(profile):
    return Features(mel_config(profile))


def replay(seed, profile, hard, max_duration=11.0):
    """Use the CWNet/CWformer QSO generator alongside random groups and noise-only negatives."""
    rng = np.random.default_rng(seed)
    cfg = create_default_config("moderate" if hard else "clean").morse
    cfg.sample_rate = mel_config(profile).sample_rate
    cfg.min_wpm, cfg.max_wpm = (7, 58) if hard else (12, 48)
    cfg.min_chars, cfg.max_chars = 4, 23
    cfg.tone_freq_min, cfg.tone_freq_max = (340, 1150) if hard else (470, 930)
    cfg.multi_segment_probability = 0.12 if hard else 0.0
    if hard:
        cfg.qrm_freq_offset_min = 45
    front = replay_frontend(profile)
    if hard and rng.random() < 0.045:
        n = int(rng.uniform(0.75, min(3.0, max_duration)) * cfg.sample_rate)
        t = np.arange(n) / cfg.sample_rate
        x = rng.normal(0, rng.uniform(0.002, 0.025), n)
        if rng.random() < 0.65:
            x += rng.uniform(0.02, 0.20) * np.sin(2 * np.pi * rng.uniform(260, 1400) * t)
        return front(x.astype(np.float32), cfg.sample_rate, field=False), [], ""
    qso = QSOCorpusGenerator(seed=int(rng.integers(0, 2**31)))
    for _ in range(30):
        wpm = float(rng.uniform(cfg.min_wpm, cfg.max_wpm))
        limit = min(24, max(4, round(wpm * min(0.63, max_duration * 0.064))))
        text = qso.generate(min_len=4, max_len=limit) if rng.random() < 0.55 else generate_text(rng, 4, limit)
        try:
            audio, text, _ = generate_sample(cfg, rng=rng, text=text, wpm=wpm, max_duration_sec=max_duration)
        except ValueError as exc:
            if "exceeds max_duration_sec" not in str(exc):
                raise
            continue  # Resample the entire utterance. Never truncate labeled audio.
        if 0.30 * cfg.sample_rate <= len(audio) <= max_duration * cfg.sample_rate and text.strip():
            return front(audio, cfg.sample_rate, field=False), encode_reference(text, synthetic=True), text
    raise RuntimeError(f"Cannot generate replay sample {seed}")


@torch.inference_mode()
def evaluate(model, field, device, batch_size, frame_limit, use_bf16=False):
    model.eval()
    val = sorted(field.valid_ids, key=lambda i: field.span[i][1])
    edits, chars, exact = 0, 0, 0
    pos = 0
    while pos < len(val):
        end = pos + 1
        while end < len(val) and end - pos < batch_size and (end - pos + 1) * field.span[val[end]][1] <= frame_limit:
            end += 1
        rows = [field.row(i) for i in val[pos:end]]
        ft, lengths, _, _ = pack(rows)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            pred = model.forward_features(ft.to(device))[0].argmax(-1).T.tolist()
        for (_, _, ref), output, n in zip(rows, pred, lengths):
            ref, hyp = normalize(ref), normalize(greedy(output[:n]))
            edits += distance(ref, hyp)
            chars += len(ref)
            exact += ref == hyp
        pos = end
    return {"edits": edits, "characters": chars, "cer": edits / chars,
            "exact": exact, "clips": len(val)}


def checkpoint(path, model, args, step, best, *, optimizer=None, rng=None):
    data = {"profile": args.profile, "model_state_dict": model.state_dict(), "step": step,
            "validation": best, "config": asdict(model.config), "args": vars(args) | {"catalog": str(args.catalog),
                 "out": str(args.out), "cache": str(args.cache), "init": str(args.init) if args.init else None,
                 "resume": str(args.resume) if args.resume else None,
                 "teacher": str(args.teacher) if args.teacher else None}}
    if optimizer is not None:
        data.update(optimizer=optimizer.state_dict(), rng=rng.bit_generator.state,
                    torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state() if torch.cuda.is_available() else None)
    tmp = path.with_suffix(".partial")
    torch.save(data, tmp)
    tmp.replace(path)


def train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("GPU explicitly required. Test WSL with ROCDXG and rocminfo first.")
    use_bf16 = device.type == "cuda" and args.precision == "bf16"
    if use_bf16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("Requested BF16 is unsupported by the selected GPU")
    rocm = device.type == "cuda" and torch.version.hip is not None
    # Highly variable lengths make per-shape MIOpen autotuning unprofitable for short batches.
    torch.backends.cudnn.benchmark = False
    prior = torch.load(args.resume or args.init, map_location="cpu", weights_only=True) if args.resume or args.init else None
    if args.resume and prior["profile"] != args.profile:
        raise ValueError("Resume profile must match checkpoint")
    model = make_model(args.profile, prior["model_state_dict"] if prior else None).to(device)
    if rocm:
        model.to(memory_format=torch.channels_last)
    if rocm and args.profile == "warm" and args.depthwise_nhwc:
        for layer in model.encoder.layers:
            layer.conv.depthwise_nhwc = True
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, foreach=device.type == "cuda")
    start, best = 0, {"cer": float("inf")}
    if args.resume:
        opt.load_state_dict(prior["optimizer"])
        rng.bit_generator.state = prior["rng"]
        torch.set_rng_state(prior["torch_rng"])
        if device.type == "cuda" and prior["cuda_rng"] is not None:
            torch.cuda.set_rng_state(prior["cuda_rng"])
        start, best = prior["step"], prior["validation"]
    del prior
    print(json.dumps({"device": str(device), "hip": torch.version.hip, "torch": torch.__version__,
                      "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
                      "precision": args.precision, "params": model.num_params, "resume_step": start}), flush=True)
    field = Field(args.catalog, args.profile, args.cache, args.workers, capture_balance=args.capture_balance)
    teacher = None
    if args.teacher:
        from neural_decoder.field_teacher import Teacher
        teacher = Teacher(args.teacher, field.meta["sha256"])
        print(json.dumps({"teacher_sha256": teacher.info["teacher_sha256"]}), flush=True)
    print(json.dumps({"split": field.meta}), flush=True)
    if not args.resume:
        initial = evaluate(model, field, device, args.batch, args.max_frames, use_bf16)
        print(json.dumps({"step": 0, "valid": initial}), flush=True)
        best = initial
        checkpoint(args.out / "best.pt", model, args, 0, best)
    updates, observed_frames, running_loss = 0, 0, 0.0
    clock = time.perf_counter()
    replay_frontend(args.profile)  # Build the constant filterbank once before starting workers.
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for step in range(start + 1, args.steps + 1):
            model.train()
            # A majority of real batches retain the new domain. Replay maintains broad timing and text coverage.
            is_replay = step <= args.synthetic_warmup or (args.replay > 0 and rng.random() < args.replay)
            if is_replay:
                fps = model.config.mel.sample_rate / model.config.mel.hop_length
                shape = frame_bucket(min(args.max_frames, 672 if args.profile == "warm" else 960), args.max_frames)
                bound = max(1, min(args.batch, args.max_frames // shape))
                seeds = rng.integers(0, 2**62, size=bound).tolist()
                hard = step > max(30, round(args.synthetic_warmup * 0.60))
                rows = list(pool.map(lambda s: replay(s, args.profile, hard, (shape - 1) / fps), seeds))
            else:
                rows, shape, clip_ids = field.train_batch(rng, args.batch, args.max_frames, args.pair_rate)
            x, lengths, target, target_lengths = pack(rows, rng if not is_replay else None, pad_to=shape)
            x, target = x.to(device), target.to(device)
            rise = min(1.0, step / args.warmup)
            fall = max(0.0, (step - args.warmup) / max(1, args.steps - args.warmup))
            opt.param_groups[0]["lr"] = args.lr * rise * (0.15 + 0.85 * (1 + math.cos(math.pi * fall)) / 2)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                log_probs, _ = model.forward_features(x)
            # FP32 CTC is supported on ROCm. No CUDA-only CuDNN length/layout assumptions.
            loss = F.ctc_loss(log_probs.float(), target, lengths, target_lengths, reduction="sum") / max(1, sum(target_lengths))
            if teacher is not None and not is_replay:
                probs, weights = teacher.batch(clip_ids, lengths, log_probs.shape[0], model.config.num_classes)
                probs, weights = probs.to(device), weights.to(device)
                loss = loss - args.teacher_weight * ((probs * log_probs).sum(-1) * weights).sum() / weights.sum().clamp(min=1)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0, error_if_nonfinite=True,
                                                 foreach=device.type == "cuda")
            opt.step()
            running_loss += float(loss.detach())
            updates += 1
            observed_frames += sum(lengths)
            if step % args.log_every == 0 or step == start + 1:
                elapsed = time.perf_counter() - clock
                print(json.dumps({"step": step, "loss": running_loss / updates, "source": "synth" if is_replay else "field",
                                  "grad": float(grad), "steps_per_s": updates / elapsed,
                                  "audio_s_per_s": observed_frames * model.config.mel.hop_length * 2
                                  / model.config.mel.sample_rate / elapsed}), flush=True)
                updates, observed_frames, running_loss, clock = 0, 0, 0.0, time.perf_counter()
            evaluated = step % args.eval_every == 0 or step == args.steps
            if evaluated:
                current = evaluate(model, field, device, args.batch, args.max_frames, use_bf16)
                print(json.dumps({"step": step, "valid": current}), flush=True)
                if current["cer"] < best["cer"]:
                    best = current
                    checkpoint(args.out / "best.pt", model, args, step, best)
            if evaluated or step % args.save_every == 0:
                checkpoint(args.out / "last.pt", model, args, step, best, optimizer=opt, rng=rng)
                clock = time.perf_counter()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--profile", choices=("warm", "compact"), default="warm")
    state = p.add_mutually_exclusive_group()
    state.add_argument("--init", type=Path)
    state.add_argument("--resume", type=Path)
    p.add_argument("--steps", type=int, default=700)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--lr", type=float, default=8e-5)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--synthetic-warmup", type=int, default=0)
    p.add_argument("--replay", type=float, default=0.20)
    p.add_argument("--capture-balance", type=float, default=0.0, help="Boost field captures with fewer clips")
    p.add_argument("--pair-rate", type=float, default=0.0, help="Join some real utterances without resetting encoder state")
    p.add_argument("--teacher", type=Path, help="Optional train-only posterior cache for compact alignment")
    p.add_argument("--teacher-weight", type=float, default=1.5)
    p.add_argument("--max-frames", type=int, default=3000, help="Approximate padded mel frames per batch")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="cuda")
    p.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    p.add_argument("--depthwise-nhwc", action="store_true", help="Use the optional ROCm 2-D depthwise layout")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--seed", type=int, default=20261206)
    args = p.parse_args()
    if args.teacher and (args.profile != "compact" or args.teacher_weight <= 0):
        p.error("Distillation uses the compact profile and a positive teacher weight")
    if not all(0 <= v <= 1 for v in (args.replay, args.capture_balance, args.pair_rate)) or min(
                                       args.steps, args.eval_every, args.save_every, args.log_every, args.batch,
                                       args.warmup, args.workers, args.threads) < 1 or args.max_frames < 400:
        p.error("Check update counts, batch limits, worker counts and replay probability")
    train(args)


if __name__ == "__main__":
    main()
