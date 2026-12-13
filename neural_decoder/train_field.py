"""Train a streaming CWformer on capture-isolated real clips plus synthetic replay."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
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
from neural_decoder.checkpoint_io import load_checkpoint, portable_args
from morse_generator import generate_sample, generate_text
from qso_corpus import QSOCorpusGenerator
from neural_decoder.conformer import ConformerConfig
from neural_decoder.cwformer import CWFormer, CWFormerConfig
from neural_decoder.mark_context import OFFSETS
from neural_decoder.field_data import (EXTENDED_PROFILES, EXTRA_TOKENS, SPELLING_PROFILES,
                                       Features, cache_field, catalog, decode_token, encode_reference, mel_config)


def make_model(profile, weights=None):
    mel = mel_config(profile)
    if profile != "compact":
        encoder = ConformerConfig(max_cache_len=250, dropout=0.06, repeat_last=profile == "loop")
        channels = 256
    else:
        encoder = ConformerConfig(d_model=128, d_ff=384, n_heads=4, n_layers=6,
                                  conv_kernel=49, max_cache_len=192, dropout=0.08)
        channels = 48
    classes = max(EXTRA_TOKENS.values()) + 1 if profile in EXTENDED_PROFILES else 53
    model = CWFormer(CWFormerConfig(mel=mel, conformer=encoder, subsample_channels=channels,
                                   subsample_dropout=0.05, num_classes=classes, spelling_head=profile in SPELLING_PROFILES,
                                   channel_normalization=profile == "pcen", timing_context=profile == "rhythm",
                                   self_conditioning=profile == "interctc", inference_chunk_ms=120,
                                   future_context_frames=8 if profile == "receiver-future" else 0,
                                   causal_level=profile in {"receiver-level", "receiver-quiet", *OFFSETS},
                                   mark_context_frames=OFFSETS.get(profile),
                                   level_reference=2.75 if profile in {"receiver-quiet", *OFFSETS} else 6.25))
    if weights is not None:
        weights = dict(weights)
        missing = classes - weights["ctc_head.weight"].shape[0]
        if missing > 0:
            # Keep learned logits and initialize added literal symbols conservatively.
            weights["ctc_head.weight"] = torch.cat((weights["ctc_head.weight"],
                                                   weights["ctc_head.weight"].new_zeros(missing, encoder.d_model)))
            weights["ctc_head.bias"] = torch.cat((weights["ctc_head.bias"],
                                                 weights["ctc_head.bias"].new_full((missing,), -8.)))
        # Newly introduced branches retain their initialized weights on transfer.
        if model.encoder.mid_logits is not None:
            for name in ("weight", "bias"):
                weights.setdefault("encoder.mid_logits." + name, weights["ctc_head." + name])
            weights.setdefault("encoder.mid_feedback.weight", model.encoder.mid_feedback.weight.detach())
        for key, tensor in model.state_dict().items():
            if key.startswith(("spectral_residual.", "receiver_band.", "phase_correction.", "carrier.", "ctc_head.spelling.", "ctc_head.mix.", "lookahead.", "future_context.", "mark_context.")) or key == "encoder.refine_gate":
                weights.setdefault(key, tensor)
        model.load_state_dict(weights, strict=True)
    return model


def load_model(path, device):
    checkpoint = load_checkpoint(path)
    if checkpoint.get("profile") == "ensemble":
        from neural_decoder.acoustic_ensemble import AcousticEnsemble
        model = AcousticEnsemble([make_model(p) for p in checkpoint["members"]], checkpoint["second_weight"])
        model.load_state_dict(checkpoint["model_state_dict"])
    elif "profile" in checkpoint:
        model = make_model(checkpoint["profile"])
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model = make_model("warm", checkpoint["model_state_dict"])
    model.decoder_defaults = checkpoint.get("decoder_defaults", {})
    model.prior_state = checkpoint.get("prior_state")
    return model.to(device).eval()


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
        self.targets = [encode_reference(c.text, extended=profile in EXTENDED_PROFILES) for c in self.clips]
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


class ChallengeField:
    def __init__(self, path, field, profile):
        from neural_decoder.field_challenge import load_challenge
        from neural_decoder.field_data import read_clip
        clips, _ = load_challenge(path, field.meta["sha256"], "valid")
        front = Features(mel_config(profile))
        self.rows = [(front(read_clip(path.parent, c), c.rate), [], c.text) for c in clips]
        self.valid_ids = range(len(clips))
        self.span = [(0, len(x)) for x, _, _ in self.rows]

    def row(self, i):
        return self.rows[i]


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
    buckets = {}
    for i in field.valid_ids:
        length = field.span[i][1]
        shape = frame_bucket(length, frame_limit) if length <= frame_limit else math.ceil(length / 256) * 256
        buckets.setdefault(shape, []).append(i)
    edits, chars, exact = 0, 0, 0
    for shape, ids in sorted(buckets.items()):
        size = max(1, min(batch_size, frame_limit // shape))
        for pos in range(0, len(ids), size):
            rows = [field.row(i) for i in ids[pos:pos+size]]
            count = len(rows)
            rows.extend([rows[-1]] * (size - count))
            ft, lengths, _, _ = pack(rows, pad_to=shape)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                pred = model.forward_features(ft.to(device))[0].argmax(-1).T.tolist()
            for (_, _, ref), output, n in zip(rows[:count], pred, lengths):
                ref, hyp = normalize(ref), normalize(greedy(output[:n]))
                edits += distance(ref, hyp)
                chars += len(ref)
                exact += ref == hyp
    return {"edits": edits, "characters": chars, "cer": edits / chars,
            "exact": exact, "clips": len(field.valid_ids)}


class MovingAverage:
    def __init__(self, model, decay, saved=None):
        self.params = list(model.parameters())
        self.decay = decay
        self.shadow = [p.detach().clone() for p in self.params] if decay else []
        if saved is not None:
            for dst, src in zip(self.shadow, saved, strict=True):
                dst.copy_(src)

    @torch.no_grad()
    def update(self):
        if self.shadow:
            torch._foreach_lerp_(self.shadow, self.params, 1 - self.decay)

    @contextmanager
    def apply(self):
        original = []
        for p, avg in zip(self.params, self.shadow):
            original.append(p.data)
            p.data = avg
        try:
            yield
        finally:
            for p, weight in zip(self.params, original):
                p.data = weight


def checkpoint(path, model, args, step, best, *, optimizer=None, rng=None, aux=None, ema=None):
    data = {"catalog_sha256": args.catalog_sha256, "profile": args.profile, "model_state_dict": model.state_dict(), "step": step,
            "validation": best, "config": asdict(model.config),
            "args": portable_args(vars(args))}
    if aux is not None:
        data["element_head"] = aux.state_dict()
    if ema and ema.shadow:
        data["ema"] = ema.shadow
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
    prior = load_checkpoint(args.resume or args.init) if args.resume or args.init else None
    if prior and prior.get("profile") == "ensemble":
        raise ValueError("Initialize training with an individual acoustic checkpoint, such as field-balanced-init.pt")
    if args.resume and prior["profile"] != args.profile:
        raise ValueError("Resume profile must match checkpoint")
    model = make_model(args.profile, prior["model_state_dict"] if prior else None).to(device)
    if rocm:
        model.to(memory_format=torch.channels_last)
    if rocm and args.profile != "compact" and args.depthwise_nhwc:
        for layer in model.encoder.layers:
            layer.conv.depthwise_nhwc = True
    fast_params = []
    aux = None
    intermediate = []
    if args.element_loss:
        from neural_decoder.element_loss import element_ctc
        aux = torch.nn.Linear(model.config.conformer.d_model, 5).to(device)
        if prior and "element_head" in prior:
            aux.load_state_dict(prior["element_head"])
        def capture(layer, inputs, outputs):
            if layer.training:
                intermediate.append(outputs[0])
        model.encoder.layers[len(model.encoder.layers) // 2 - 1].register_forward_hook(capture)
        fast_params.extend(aux.parameters())
    carrier_outputs = []
    if model.carrier is not None:
        def retain_supervision(module, inputs, output):
            if module.training:
                carrier_outputs.append(output[1:3])
        model.carrier.register_forward_hook(retain_supervision)
        fast_params.extend(model.carrier.parameters())
    fast_params.extend(model.spectral_residual.parameters())
    if model.receiver_band is not None:
        fast_params.extend(model.receiver_band.parameters())
    if model.phase_correction is not None:
        fast_params.extend(model.phase_correction.parameters())
    mid_outputs = []
    if model.encoder.mid_logits is not None:
        def retain_mid(module, inputs, output):
            if module.training:
                mid_outputs.append(output)
        model.encoder.mid_logits.register_forward_hook(retain_mid)
        fast_params.extend(model.encoder.mid_logits.parameters())
        fast_params.extend(model.encoder.mid_feedback.parameters())
    spell_outputs = []
    if model.lookahead is not None:
        fast_params.extend(model.lookahead.parameters())
    if args.profile in SPELLING_PROFILES:
        def retain_spelling(module, inputs, output):
            if module.training:
                spell_outputs.append(output)
        model.ctc_head.spelling.register_forward_hook(retain_spelling)
    if args.profile in EXTENDED_PROFILES:
        fast_params.extend(model.ctc_head.parameters())
    fast_ids = {id(w) for w in fast_params}
    groups = [dict(params=[w for w in model.parameters() if id(w) not in fast_ids])]
    if fast_params:
        groups.append(dict(params=fast_params))
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=0.01, foreach=device.type == "cuda")
    trainable = [param for group in groups for param in group["params"]]
    start, best = 0, {"cer": float("inf")}
    if args.resume:
        opt.load_state_dict(prior["optimizer"])
        rng.bit_generator.state = prior["rng"]
        torch.set_rng_state(prior["torch_rng"])
        if device.type == "cuda" and prior["cuda_rng"] is not None:
            torch.cuda.set_rng_state(prior["cuda_rng"])
        start, best = prior["step"], prior["validation"]
    average = MovingAverage(model, args.ema, prior.get("ema") if args.resume else None)
    prior_catalog = prior.get("catalog_sha256") if args.resume else None
    del prior
    print(json.dumps({"device": str(device), "hip": torch.version.hip, "torch": torch.__version__,
                      "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
                      "precision": args.precision, "params": model.num_params, "resume_step": start}), flush=True)
    field = Field(args.catalog, args.profile, args.cache, args.workers, capture_balance=args.capture_balance)
    args.catalog_sha256 = field.meta["sha256"]
    if prior_catalog and prior_catalog != args.catalog_sha256:
        raise ValueError("Resume requires the same corpus")
    hybrid = None
    if args.hybrid or args.weak_replay:
        from neural_decoder.hybrid_audio import HybridAudio
        hybrid = HybridAudio(args.catalog.parent, field.clips, Path(__file__).resolve().parents[1] / "recordings",
                             extended=args.profile in EXTENDED_PROFILES)
    receiver_views = None
    if args.rf_replay:
        from neural_decoder.rf_pairs import ReceiverViews
        receiver_views = ReceiverViews(args.rf_cache, field.clips, field.meta,
                                       extended=args.profile in EXTENDED_PROFILES)
    additional = None
    if args.session_labels:
        from neural_decoder.session_training import SessionPool
        additional = SessionPool(args.session_labels)
        hybrid.noise.extend(additional.bed_samples())
    marks = None
    timings = None
    if args.mark_targets:
        from neural_decoder.mark_targets import MarkTargets, guided_loss
        marks = MarkTargets(args.mark_targets, field, frame_ms=1000 * model.config.mel.hop_length / model.config.mel.sample_rate)
        if hybrid is not None:
            hybrid.marks = marks.rows
        if args.sender_timings:
            from neural_decoder.sender_timing import SenderTimings
            timings = SenderTimings(field.clips, marks.rows)
    teacher = None
    if args.teacher:
        from neural_decoder.field_teacher import Teacher
        teacher = Teacher(args.teacher, field.meta["sha256"])
        print(json.dumps({"teacher_sha256": teacher.info["teacher_sha256"]}), flush=True)
    challenge = ChallengeField(args.dev_challenge, field, args.profile) if args.dev_challenge else None
    def validation():
        result = evaluate(model, field, device, args.batch, args.max_frames, use_bf16)
        if challenge:
            extra = evaluate(model, challenge, device, args.batch, args.max_frames, use_bf16)
            result.update(challenge_cer=extra["cer"], objective=.7*result["cer"] + .3*extra["cer"])
        return result
    clean_teacher = None
    if args.clean_teacher:
        with torch.random.fork_rng(devices=[]):
            clean_teacher = load_model(args.clean_teacher, device)
        if clean_teacher.config.mel.hop_length != model.config.mel.hop_length or clean_teacher.config.mel.sample_rate != model.config.mel.sample_rate:
            raise ValueError("Paired teacher and student must share the output time grid")
        clean_front = Features(clean_teacher.config.mel)
    print(json.dumps({"split": field.meta}), flush=True)
    if not args.resume:
        initial = validation()
        print(json.dumps({"step": 0, "valid": initial}), flush=True)
        best = initial
        checkpoint(args.out / "best.pt", model, args, 0, best, aux=aux)
    updates, observed_frames, running_loss = 0, 0, 0.0
    clock = time.perf_counter()
    replay_frontend(args.profile)  # Build the constant filterbank once before starting workers.
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for step in range(start + 1, args.steps + 1):
            model.train()
            # A majority of real batches retain the new domain. Replay maintains broad timing and text coverage.
            is_replay = step <= args.synthetic_warmup or (args.replay > 0 and rng.random() < args.replay)
            is_hybrid = args.hybrid > 0 and not is_replay and rng.random() < args.hybrid
            is_weak = args.weak_replay > 0 and is_replay and rng.random() < args.weak_replay
            if is_replay or is_hybrid:
                fps = model.config.mel.sample_rate / model.config.mel.hop_length
                shape = frame_bucket(min(args.max_frames, 672 if args.profile != "compact" else 960), args.max_frames)
                if args.hybrid and rng.random() < .25:
                    seconds = 24. if args.field_stress and rng.random() < .2 else 14.4
                    shape = min(args.max_frames, round(seconds * fps))
                bound = max(1, min(args.batch, args.max_frames // shape))
                seeds = rng.integers(0, 2**62, size=bound).tolist()
                hard = step > max(30, round(args.synthetic_warmup * 0.60))
                duration = (shape - 1) / fps
                if is_hybrid:
                    use_rf = receiver_views is not None and rng.random() < args.rf_replay
                    use_local = additional is not None and rng.random() < args.session_replay
                    def generate(s):
                        if use_local:
                            local = additional.example(s, replay_frontend(args.profile), duration,
                                                       return_clean=clean_teacher is not None)
                            if local is not None:
                                return local
                        if use_rf:
                            return receiver_views.example(s, replay_frontend(args.profile), duration,
                                                          return_clean=clean_teacher is not None, wide_rate=args.rf_wide_rate)
                        return hybrid.example(s, replay_frontend(args.profile), duration, stress=args.field_stress,
                                              return_clean=clean_teacher is not None, balance_tempo=args.tempo_balance)
                elif is_weak:
                    from neural_decoder.weak_signal import RATE, waveform
                    def generate(s):
                        audio, text, meta = waveform(s, duration, hybrid.noise, extended=args.profile in EXTENDED_PROFILES,
                                                     alignment=model.carrier is not None, timings=timings)
                        tokens = encode_reference(text, synthetic=True, extended=args.profile in EXTENDED_PROFILES)
                        row = replay_frontend(args.profile)(audio, RATE, field=False), tokens, text
                        return (*row, meta["alignment"]) if model.carrier is not None else row
                else:
                    def generate(s):
                        return replay(s, args.profile, hard, duration)
                rows = list(pool.map(generate, seeds))
            else:
                rows, shape, clip_ids = field.train_batch(rng, args.batch, args.max_frames, args.pair_rate)
            clean_batch = None
            if is_hybrid and clean_teacher is not None:
                clean_rows = [(clean_front(row[3], 8000), [], "") for row in rows]
                rows = [row[:3] for row in rows]
                clean_batch = pack(clean_rows, pad_to=shape)[0]
            annotations = None
            guided = []
            if marks is not None and not (is_hybrid or is_replay):
                annotations, guided = marks.batch(clip_ids, rows)
            if is_weak and model.carrier is not None:
                annotations = [row[3] for row in rows]
                rows = [row[:3] for row in rows]
            crop_offsets = [0] * len(rows)
            if args.receiver_starts:
                # Match a receiver opened mid-traffic. A field crop has 160 ms of
                # imposed silence before its first real sample and synthetic word edges.
                for i, (features, labels, text) in enumerate(rows):
                    if rng.random() >= args.receiver_starts or not labels or labels[0] != 1 or labels[-1] != 1:
                        continue
                    if not (is_replay or is_hybrid):
                        mel = model.config.mel
                        offset = round(.16 * mel.sample_rate / (2 * mel.hop_length))
                        features = features[2 * offset:]
                        crop_offsets[i] = offset
                        if annotations and len(annotations[i][0]):
                            key, pitch = annotations[i]
                            annotations[i] = (key[2 * offset:], pitch)
                    rows[i] = (features, labels[1:-1], text)
                guided = [(i,t,max(0,frame-crop_offsets[i])) for i,t,frame in guided]
            x, lengths, target, target_lengths = pack(rows, rng if not is_replay else None, pad_to=shape)
            x, target = x.to(device), target.to(device)
            rise = min(1.0, step / args.warmup)
            fall = max(0.0, (step - args.warmup) / max(1, args.steps - args.warmup))
            opt.param_groups[0]["lr"] = args.lr * rise * (0.15 + 0.85 * (1 + math.cos(math.pi * fall)) / 2)
            if fast_params:
                opt.param_groups[1]["lr"] = args.branch_lr_scale * opt.param_groups[0]["lr"]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                log_probs, _ = model.forward_features(x)
            # FP32 CTC is supported on ROCm. No CUDA-only CuDNN length/layout assumptions.
            loss = F.ctc_loss(log_probs.float(), target, lengths, target_lengths, reduction="sum") / max(1, sum(target_lengths))
            if mid_outputs:
                mid_scores = mid_outputs.pop().float().log_softmax(-1).transpose(0, 1)
                loss = loss + args.intermediate_loss * F.ctc_loss(
                    mid_scores, target, lengths, target_lengths, reduction="sum") / max(1, sum(target_lengths))
            if teacher is not None and not (is_replay or is_hybrid):
                probs, weights = teacher.batch(clip_ids, lengths, log_probs.shape[0], model.config.num_classes)
                probs, weights = probs.to(device), weights.to(device)
                loss = loss - args.teacher_weight * ((probs * log_probs).sum(-1) * weights).sum() / weights.sum().clamp(min=1)
            if args.risk_weight and step % 3 == 0:
                from neural_decoder.sequence_risk import expected_cer
                loss = loss + args.risk_weight * expected_cer(log_probs, rows, lengths, rng)
            if guided:
                loss = loss + args.guidance * guided_loss(log_probs, guided, lengths, 2 * marks.frame_ms)
                if args.word_gap_loss:
                    from neural_decoder.mark_targets import word_gap_loss
                    windows = [(i, max(0,a-crop_offsets[i]), b-crop_offsets[i], label) for i, name in enumerate(clip_ids)
                               for a, b, label in marks.word_gaps.get(name, ())
                               if a-crop_offsets[i] < lengths[i] and max(a,crop_offsets[i]) <= b]
                    if windows:
                        loss = loss + args.word_gap_loss * word_gap_loss(log_probs, lengths, windows)
            if args.greedy_margin and step % 2 == 0:
                from neural_decoder.greedy_alignment import greedy_margin
                loss = loss + args.greedy_margin * greedy_margin(log_probs, rows, lengths)
            if clean_batch is not None:
                with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    soft = clean_teacher.forward_features(clean_batch.to(device))[0].exp()
                mask = torch.arange(len(soft), device=device)[:, None] < torch.tensor(lengths, device=device)[None]
                weight = (.08 + 1 - soft[:, :, 0]) * mask
                cross_entropy = -(soft * log_probs[..., :soft.size(-1)]).sum(-1)
                loss = loss + args.consistency * (weight * cross_entropy).sum() / weight.sum().clamp_min(1)
            if spell_outputs:
                spell = spell_outputs.pop().transpose(0, 1)
                loss = loss + args.spelling_loss * F.ctc_loss(spell, target, lengths, target_lengths,
                                        reduction="sum") / max(1, sum(target_lengths))
            if carrier_outputs:
                key, pitch = carrier_outputs.pop()
                if annotations:
                    from neural_decoder.carrier_encoder import supervision
                    loss = loss + args.key_loss * supervision(key, pitch, annotations)
            if aux is not None:
                auxiliary_logits = aux(intermediate.pop().float()).transpose(0, 1)
                loss = loss + args.element_loss * element_ctc(auxiliary_logits, rows, lengths)
            if args.masked_receiver and step % 4 == 0:
                from neural_decoder.receiver_consistency import masked_loss
                loss = loss + args.masked_receiver * masked_loss(
                    model, clean_teacher, replay_frontend(args.profile), clean_front, receiver_views,
                    additional, args.seed, step, device, use_bf16, hybrid.noise)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(trainable, 3.0, error_if_nonfinite=True,
                                                 foreach=device.type == "cuda")
            opt.step()
            average.update()
            running_loss += float(loss.detach())
            updates += 1
            observed_frames += sum(lengths)
            if step % args.log_every == 0 or step == start + 1:
                elapsed = time.perf_counter() - clock
                print(json.dumps({"step": step, "loss": running_loss / updates, "source": "synth" if is_replay else "hybrid" if is_hybrid else "field",
                                  "grad": float(grad), "steps_per_s": updates / elapsed,
                                  "audio_s_per_s": observed_frames * model.config.mel.hop_length * 2
                                  / model.config.mel.sample_rate / elapsed}), flush=True)
                updates, observed_frames, running_loss, clock = 0, 0, 0.0, time.perf_counter()
            evaluated = step % args.eval_every == 0 or step == args.steps
            if evaluated:
                with average.apply():
                    current = validation()
                    print(json.dumps({"step": step, "valid": current}), flush=True)
                    if current.get("objective", current["cer"]) < best.get("objective", best["cer"]):
                        best = current
                        checkpoint(args.out / "best.pt", model, args, step, best, aux=aux)
            if evaluated or step % args.save_every == 0:
                checkpoint(args.out / "last.pt", model, args, step, best, optimizer=opt, rng=rng, aux=aux, ema=average)
                if additional is not None:
                    additional.save_usage(args.out / "session-usage.json", step)
                clock = time.perf_counter()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--profile", choices=("warm", "compact", "dual", "loop", "fine", "literal", "keytrack", "keycode", "context", "pcen", "rhythm", "interctc", "receiver", "phase"), default="warm")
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
    p.add_argument("--mark-targets", type=Path, help="Train-only archive of carrier and mark times")
    p.add_argument("--risk-weight", type=float, default=0., help="Expected CER weight on every third update")
    p.add_argument("--ema", type=float, default=0., help="EMA decay for validation and inference checkpoints")
    p.add_argument("--guidance", type=float, default=.14, help="Weight of measured emission window loss")
    p.add_argument("--word-gap-loss", type=float, default=0., help="Use reviewed inter-character word boundaries")
    p.add_argument("--sender-timings", action="store_true", help="Synthesize from actual training sender rhythms")
    p.add_argument("--greedy-margin", type=float, default=0., help="Margin on transcript-constrained CTC paths")
    p.add_argument("--intermediate-loss", type=float, default=.22, help="Intermediate CTC loss on self-conditioned encoders")
    p.add_argument("--receiver-starts", type=float, default=0., help="Train without imposed field pre-roll and crop-edge spaces")
    p.add_argument("--clean-teacher", type=Path, help="Frozen clean-view teacher for paired mixed audio")
    p.add_argument("--consistency", type=float, default=.35)
    p.add_argument("--dev-challenge", type=Path, help="Validation-only paired field stress manifest")
    p.add_argument("--spelling-loss", type=float, default=.18, help="CTC weight for the Morse spelling posterior")
    p.add_argument("--key-loss", type=float, default=.2, help="Key-state and carrier supervision in the keytrack profile")
    p.add_argument("--field-stress", action="store_true", help="Add in-band noise and locally varying tempo to real clips")
    p.add_argument("--tempo-balance", action="store_true", help="Sample target real-clip speeds log-uniformly from 8 to 55 WPM")
    p.add_argument("--weak-replay", type=float, default=0, help="Fraction of replay drawn from SNR-calibrated synthesis")
    p.add_argument("--element-loss", type=float, default=0, help="Weight of intermediate mark-sequence CTC loss")
    p.add_argument("--branch-lr-scale", type=float, default=1, help="Learning rate multiplier for new heads")
    p.add_argument("--hybrid", type=float, default=0, help="Fraction of non-replay batches drawn from waveform mixtures")
    p.add_argument("--rf-cache", type=Path, help="Verified baseband extracted from original training RF")
    p.add_argument("--rf-replay", type=float, default=0, help="Fraction of hybrid batches re-rendered from original RF")
    p.add_argument("--rf-wide-rate", type=float, default=0, help="Fraction of RF turns shifted to an upper receiver audio band")
    p.add_argument("--session-labels", nargs="+", type=Path, help="Time-reserved local RF training manifests")
    p.add_argument("--session-replay", type=float, default=0, help="Fraction of hybrid batches using additional local RF")
    p.add_argument("--masked-receiver", type=float, default=0, help="Paired masked consistency on unlabeled RF")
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
    if not 0 <= args.ema < 1:
        p.error("EMA decay must lie in [0, 1)")
    if args.word_gap_loss < 0 or (args.word_gap_loss and not args.mark_targets):
        p.error("A positive word-gap loss requires --mark-targets")
    if args.sender_timings and (not args.weak_replay or not args.mark_targets):
        p.error("Empirical sender synthesis requires --weak-replay and --mark-targets")
    if args.greedy_margin < 0:
        p.error("Greedy margin weight must be nonnegative")
    if not 0 <= args.rf_replay <= 1 or (args.rf_replay and (not args.rf_cache or not args.hybrid)):
        p.error("RF replay requires a training RF cache, nonzero hybrid fraction and probability in [0,1]")
    if not 0 <= args.rf_wide_rate <= 1 or (args.rf_wide_rate and not args.rf_replay):
        p.error("Wideband RF training requires RF replay and a probability in [0,1]")
    if not 0 <= args.session_replay <= 1 or (args.session_replay and not args.session_labels) or (args.session_labels and not args.hybrid):
        p.error("Local RF replay requires training-partition labels and hybrid waveform batches")
    if args.masked_receiver < 0 or (args.masked_receiver and not (args.clean_teacher and args.rf_replay)):
        p.error("Masked receiver consistency requires a clean acoustic teacher and paired RF")
    if args.branch_lr_scale <= 0 or args.element_loss < 0:
        p.error("Check auxiliary loss and branch LR scale")
    if args.teacher and (args.profile != "compact" or args.teacher_weight <= 0):
        p.error("Distillation uses the compact profile and a positive teacher weight")
    if not all(0 <= v <= 1 for v in (args.weak_replay, args.hybrid, args.replay, args.capture_balance, args.pair_rate,
                                      args.receiver_starts)) or min(
                                       args.steps, args.eval_every, args.save_every, args.log_every, args.batch,
                                       args.warmup, args.workers, args.threads) < 1 or args.max_frames < 400:
        p.error("Check update counts, batch limits, worker counts and replay probability")
    from filelock import FileLock
    args.out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.out / "training.lock"), timeout=0):
        train(args)


if __name__ == "__main__":
    main()
