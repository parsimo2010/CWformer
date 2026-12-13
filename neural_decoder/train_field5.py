"""Matched single-network field continuations on original, expanded and measured-stress audio."""

import argparse
import json
import math
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from filelock import FileLock

from neural_decoder.character_risk import cold_example, string_risk
from neural_decoder.checkpoint_io import load_checkpoint
from neural_decoder.continuous_training import (
    ReviewedIntervals,
    acoustic_example,
    partial_ctc,
)
from neural_decoder.field5_audio import keyed_waveform, rescale_features
from neural_decoder.field5_data import BENCH, INPUTS, ROOT, SurveyAudio
from neural_decoder.field5_rates import learning_groups, set_rate
from neural_decoder.field_data import Features, encode_reference
from neural_decoder.hybrid_audio import HybridAudio
from neural_decoder.keyed_splices import KeyedSplices
from neural_decoder.mark_targets import MarkTargets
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

ARMS = (
    "base",
    "measured",
    "real",
    "combined",
    "tail",
    "risk",
    "refine",
    "coverage",
    "balanced",
    "inventory",
)
ORIGINAL = "646bd6852ede29229e07a4f3c5b8640eadde5bb608c566dc8402c8ae7a5cded7"


def seed_for(seed, step, stream=0):
    return np.random.default_rng([seed, step, stream, 105])


def kind_for(seed, step, arm):
    """Use the same branch and seed for every matched update in the four-way factorial."""
    u = seed_for(seed, step, 1).random()
    if arm == "coverage":
        if step % 3 != 1:
            return "survey"
        return str(
            seed_for(seed, step, 4).choice(
                ["reviewed", "field", "echo", "measured", "hybrid", "spliced"],
                p=[0.34, 0.17, 0.26, 0.06, 0.07, 0.10],
            )
        )
    if arm == "balanced":
        return str(
            seed_for(seed, step, 4).choice(
                ["reviewed", "field", "survey", "hard", "echo", "measured", "hybrid", "spliced"],
                p=[0.25, 0.14, 0.23, 0.11, 0.13, 0.04, 0.04, 0.06],
            )
        )
    if arm == "tail":
        return str(
            seed_for(seed, step, 4).choice(
                ["reviewed", "field", "survey", "hard", "measured", "hybrid", "spliced"],
                p=[0.19, 0.13, 0.32, 0.10, 0.16, 0.05, 0.05],
            )
        )
    if arm == "refine":
        return str(
            seed_for(seed, step, 4).choice(
                ["reviewed", "field", "survey", "hard", "measured", "hybrid", "spliced"],
                p=[0.34, 0.20, 0.26, 0.06, 0.05, 0.04, 0.05],
            )
        )
    if u < 0.24:
        return "reviewed"
    if u < 0.42:
        return "field"
    if u < 0.69:
        if arm in ("base", "measured"):
            return "reviewed" if seed_for(seed, step, 2).random() < 0.52 else "field"
        return "survey"
    if u < 0.86:
        return "synthetic" if arm in ("base", "real") else "measured"
    if u < 0.93:
        return "hybrid"
    return "spliced"


def attenuate(x, rng, usage, chance):
    if rng.random() >= chance:
        return x
    db = rng.uniform(-41, -9)
    usage["lower_gain"] += 1
    usage["below_minus_30"] += int(db <= -30)
    return rescale_features(x, db)


def sample_keys(k, usage):
    usage["synth_keyed"] += len(k["keys"])
    usage["synth:" + k["mode"]] += 1
    usage["set_snr_le_5"] += int(k["snr_db"] <= 5)
    usage["set_snr_le_0"] += int(k["snr_db"] <= 0)
    usage["set_wpm_le_10"] += int(k["wpm"] <= 10)
    usage["set_wpm_gt_50"] += int(k["wpm"] > 50)
    usage["synth_irregular"] += int(k["hand"])
    usage["synth_qrm"] += int(k["qrm"] is not None)
    if "selective" in k:
        usage["synth_delayed_path"] += int(k["selective"])
        usage["synth_stronger_qrm"] += int(bool(k["qrm"] and k["qrm"]["down_db"] < 0))


def coverage_steps(batches, cycles=1):
    """Two survey visits per triplet, ending exactly on a complete exposure cycle."""
    if batches < 1 or cycles < 1:
        raise ValueError("No complete survey cycle")
    visits = batches * cycles
    return visits + (visits + 1) // 2


class Batches:
    def __init__(self, args, model):
        self.args = args
        self.usage = Counter()
        self.reviewed = ReviewedIntervals(
            additional=True, bank=getattr(args, "preload_intervals", None)
        )
        if getattr(args, "background_rate", 0):
            from neural_decoder.receiver_background import Backgrounds

            self.backgrounds = Backgrounds(self.reviewed)
        field = Field(args.catalog, args.profile, args.cache, 3, capture_balance=0.48)
        if field.meta["sha256"] != ORIGINAL:
            raise ValueError("Original field catalog changed")
        self.field = field
        donors = None
        if getattr(args, "preload_donors", None):
            from neural_decoder.donor_cache import Donors

            donors = Donors(args.catalog.parent, field.clips).load(args.preload_donors)
        self.front = Features(model.config.mel)
        self.hybrid = HybridAudio(
            args.catalog.parent,
            field.clips,
            Path("recordings"),
            extended=True,
            preserve_keying=True,
            donors=donors,
        )
        marks = MarkTargets(args.marks, field)
        self.hybrid.marks = marks.rows
        self.timing = SenderTimings(field.clips, marks.rows)
        self.reception = None
        if getattr(args, "reception_rate", 0) or getattr(args, "warp_rate", 0):
            if getattr(args, "warp_rate", 0):
                from neural_decoder.field_warp import Warped as Reception
            else:
                from neural_decoder.field_reception import Reception

            self.reception = Reception(
                args.catalog.parent, field.clips, marks.rows, donors, self.hybrid.noise
            )
            args.reception_eligible = len(self.reception.guide)
        self.splices = KeyedSplices(
            args.catalog.parent, field.clips, marks.rows, self.hybrid.noise, donors=donors
        )
        self.survey = None
        self.carrier_targets = None
        self.competitors = None
        self.cropper = None
        if args.arm not in ("base", "measured"):
            if not args.surveys:
                raise ValueError("New field training requires sealed additional reviews")
            self.survey = SurveyAudio(
                args.surveys,
                args.seed,
                (c.sha for c in field.clips),
                frame_budget=getattr(args, "frame_budget", 2048),
                withhold=getattr(args, "withhold", None),
            )
            if getattr(args, "bank", None):
                self.survey.use_bank(args.bank)
                if getattr(args, "preload_pcm", False):
                    self.survey.bank.preload()
                args.audio_hash = self.survey.bank.hash
            args.extra_sha256 = self.survey.identity
            args.extra_sources = dict(self.survey.by_source)
            args.extra_removed = dict(self.survey.dropped)
            if getattr(args, "history_rate", 0):
                from neural_decoder.survey_context import ContextBank

                self.context = ContextBank(Path(args.history_bank), self.survey)
                args.history_sha256 = self.context.hash
            if getattr(args, "edge_rate", 0):
                from neural_decoder.crop_edges import PartialEdges

                self.cropper = PartialEdges(self.survey)
            if any(
                getattr(args, k, 0)
                for k in ("carrier_weight", "receiver_noise", "tempo_rate", "competitor_rate")
            ):
                from neural_decoder.survey_objectives import CarrierTargets

                self.carrier_targets = CarrierTargets(self.survey, self.hybrid.noise)
            if getattr(args, "competitor_rate", 0):
                from neural_decoder.survey_competitor import Competitors

                self.competitors = Competitors(self.survey, self.carrier_targets.guide)
                args.competitor_eligible = sum(map(len, self.competitors.groups.values()))
            if getattr(args, "switch_rate", 0):
                from neural_decoder.survey_switches import Switches

                self.switches = Switches(
                    self.survey,
                    self.hybrid.noise,
                    self.carrier_targets.guide if self.carrier_targets else None,
                )
                args.switch_eligible = self.switches.eligible
            if args.arm in ("coverage", "balanced", "inventory"):
                from neural_decoder.survey_rhythm import SurveyRhythms

                self.rhythms = SurveyRhythms(self.survey)
                args.timing_donors = dict(self.rhythms.counts)
                self.survey.plan(0)
                args.survey_batches = len(self.survey.batches)
                if args.arm == "coverage":
                    args.steps = coverage_steps(args.survey_batches, args.cycles)
                elif args.arm == "inventory":
                    from neural_decoder.inventory import Inventory

                    self.inventory = Inventory(
                        field, self.reviewed, self.survey, args.seed, args.frame_budget
                    )
                    args.inventory_sha256 = self.inventory.identity
                    args.inventory_batches = dict(self.inventory.counts)
                    args.inventory_expected = dict(self.inventory.expected)
                    args.steps = len(self.inventory.plan)
        elif args.surveys:
            raise ValueError("Matched old-data control cannot take new audio")
        args.catalog_sha256 = field.meta["sha256"]

    def next(self, step):
        args, u = self.args, self.usage
        rng = seed_for(args.seed, step)
        gain = seed_for(args.seed, step, 3)
        if args.arm == "inventory":
            kind, shape, indexes = self.inventory.take(step)
        else:
            kind = kind_for(args.seed, step, args.arm)
            if (
                kind == "reviewed"
                and getattr(args, "switch_rate", 0)
                and seed_for(args.seed, step, 64).random() < args.switch_rate
            ):
                kind = "switch"
        chance = 0.18 if args.arm == "refine" else 0.29
        examples = []
        rows = []
        if kind in ("reviewed", "interval"):
            for j in indexes if kind == "interval" else range(3):
                if kind == "interval":
                    part = self.inventory.parts[j]
                    u["interval:" + part.source] += 1
                    u["interval_count"] += 1
                    u["interval_keyed"] += len(part.ends)
                    if not part.ends:
                        u["confirmed_quiet_samples"] += part.stop - part.start
                else:
                    part = self.reviewed.draw(rng)
                signal = self.reviewed.loaded.get(part.path)
                if rng.random() < 0.32:
                    sample = cold_example(part, self.front, signal)
                    u["cold"] += 1
                else:
                    sample = acoustic_example(
                        part, self.front, round(rng.uniform(1, 8) * 8000), signal
                    )
                    u["with_context"] += 1
                x = attenuate(sample[0], gain, u, chance)
                examples.append((x, *sample[1:]))
                rows.append((x, [], ""))
                u["reviewed:" + part.source] += 1
                u["reviewed_keyed"] += len(part.ends)
                u["real_negatives"] += int(not part.ends)
            if kind == "reviewed" and getattr(args, "background_rate", 0):
                negative = seed_for(args.seed, step, 131)
                if negative.random() < args.background_rate:
                    sample = self.backgrounds.draw(negative, u, self.front)
                    x = attenuate(sample[0], negative, u, chance)
                    examples.append((x, *sample[1:]))
                    rows.append((x, [], ""))
                    u["real_negatives"] += 1
                    u["cold"] += 1
            if kind == "reviewed" and getattr(args, "history_rate", 0):
                context_rng = seed_for(args.seed, step, 139)
                if context_rng.random() < args.history_rate:
                    for _ in range(2):
                        i = int(context_rng.integers(len(self.survey.rows)))
                        sample = self.context.draw(
                            i, self.front, context_rng, u, history=not args.silence_history
                        )
                        x = attenuate(sample[0], context_rng, u, chance)
                        examples.append((x, *sample[1:]))
                        rows.append((x, [], ""))
            block = pack(rows, align=96)
        elif kind == "switch":
            for draw in range(3):
                pcm, label, text = self.switches.example(seed_for(args.seed, step, 65 + draw), u)
                rows.append((self.front(pcm, 8000), label, text))
            block = pack(rows, align=96)
        elif kind == "survey" or kind == "hard":
            perturb = None
            paired = getattr(args, "consistency_weight", 0)
            reference_features = []
            if self.carrier_targets is not None:
                self.carrier_targets.batch.clear()
                enrich = seed_for(args.seed, step, 21)
                tempo_rng = seed_for(args.seed, step, 73)
                rival_rng = seed_for(args.seed, step, 98)

                def perturb(audio, c, delta):
                    if paired:
                        from neural_decoder.survey_consistency import reference

                        marks, hz = self.carrier_targets.guide[c.id]
                        reference_features.append(
                            reference(
                                audio,
                                c,
                                (marks, hz + delta),
                                tempo_rng,
                                args.tempo_rate,
                                self.front,
                            )
                        )
                    audio = self.carrier_targets.perturb(
                        audio, c, delta, enrich, u, args.receiver_noise
                    )
                    if getattr(args, "tempo_rate", 0):
                        from neural_decoder.survey_tempo import vary

                        batch = self.carrier_targets.batch
                        audio, batch[-1] = vary(
                            audio, c, batch[-1], tempo_rng, u, args.tempo_rate
                        )
                    if self.competitors is not None:
                        audio, _ = self.competitors.add(
                            audio,
                            c,
                            self.carrier_targets.batch[-1],
                            rival_rng,
                            u,
                            args.competitor_rate,
                        )
                    return audio

            crop = None
            if self.cropper is not None:
                edge_rng = seed_for(args.seed, step, 41)

                def crop(audio, clip, labels):
                    return self.cropper.example(audio, clip, labels, edge_rng, u, args.edge_rate)

            rows, shape = self.survey.draw(
                u[kind], rng, self.front, repeat_hard=(kind == "hard"), perturb=perturb, crop=crop
            )
            block = pack(rows, pad_to=shape)
            if paired:
                from neural_decoder.survey_consistency import pack_reference

                self.reference_features = pack_reference(reference_features, rows, shape)
                u["paired_receptions"] += len(rows)
            u["new_wavs"] += len(rows)
            u["new_keyed"] += sum(sum(i != 1 for i in r[1]) for r in rows)
        elif kind in ("field", "original"):
            if kind == "original":
                rows = [self.field.row(i) for i in indexes]
                ids = [self.field.clips[i].id for i in indexes]
                for i in indexes:
                    u["original:" + self.field.clips[i].capture] += 1
                    u["original_count"] += 1
            else:
                rows, shape, ids = self.field.train_batch(rng, 12, 2048, pair_rate=0.17)
            if self.reception is not None:
                rows = self.reception.apply(
                    rows,
                    ids,
                    seed_for(args.seed, step, 107),
                    u,
                    args.reception_rate or getattr(args, "warp_rate", 0),
                    self.front,
                )
            rows = [(attenuate(x, gain, u, chance), y, txt) for x, y, txt in rows]
            block = pack(rows, pad_to=shape)
            u["field_wavs"] += len(rows)
        else:
            for s in rng.integers(0, 2**62, 3):
                seed = int(s)
                if kind == "hybrid":
                    rows.append(
                        self.hybrid.example(
                            seed, self.front, 6.69, stress=True, balance_tempo=True
                        )
                    )
                    continue
                if kind == "spliced":
                    y, lbl, info = self.splices.waveform(seed)
                    u["spliced_keyed"] += len(info["keys"])
                elif kind == "echo":
                    from neural_decoder.survey_synthetic import recorded_sender

                    generator = recorded_sender
                    if (
                        getattr(args, "burst_rate", 0)
                        and seed_for(seed, step, 119).random() < args.burst_rate
                    ):
                        from neural_decoder.survey_bursts import burst_sender

                        generator = burst_sender
                    elif (
                        getattr(args, "pause_rate", 0)
                        and seed_for(seed, step, 123).random() < args.pause_rate
                    ):
                        from neural_decoder.survey_spacing import spaced_sender

                        generator = spaced_sender
                    y, lbl, info = generator(
                        seed, noise_bank=self.hybrid.noise, timings=self.rhythms
                    )
                    if info.get("varied_words"):
                        u["synth_pause_trials"] += 1
                        u["synth_varied_words"] += sum(k["word_before"] for k in info["keys"])
                    if info["mode"] == "burst":
                        u["synth_pace_changes"] += info["pace_changes"]
                        u["synth_hesitations"] += info["hesitations"]
                        u["synth_burst_samples"] += len(y)
                    sample_keys(info, u)
                elif kind == "measured":
                    y, lbl, info = keyed_waveform(
                        seed, noise_bank=self.hybrid.noise, timings=self.timing
                    )
                    sample_keys(info, u)
                else:
                    y, lbl, _ = waveform(
                        seed, 6.69, self.hybrid.noise, extended=True, timings=self.timing
                    )
                label = encode_reference(lbl, extended=True, synthetic=kind == "synthetic")
                rows.append((self.front(y, 8000, field=False), label, lbl))
            block = pack(rows, pad_to=672)
        u[kind] += 1
        u["examples"] += len(rows)
        u["feature_frames"] += sum(len(row[0]) for row in rows)
        u["updates"] += 1
        return kind, block, examples, rows

    def report(self):
        report = dict(
            training_usage=dict(self.usage),
            survey_usage=dict(self.survey.seen) if self.survey else {},
        )
        if self.survey and self.survey.batches:
            cycles, part = divmod(self.usage["survey"], len(self.survey.batches))
            report["coverage"] = {
                "full_cycles": cycles,
                "current_batches": part,
                "batches_per_cycle": len(self.survey.batches),
            }
            if (
                self.args.arm in ("coverage", "inventory")
                and self.usage["updates"] == self.args.steps
            ):
                if self.args.arm == "inventory":
                    self.inventory.check(self.usage)
                expected = {k: v * self.args.cycles for k, v in self.survey.by_source.items()}
                if cycles != self.args.cycles or part or dict(self.survey.seen) != expected:
                    raise ValueError("Survey cycle incomplete, repeated, or undercounted")
        return report


def reference_paths(args):
    refs = [
        args.catalog,
        args.marks,
        BENCH / "protocol.md",
        BENCH / "synthesis.json",
        BENCH / "training.md",
    ]
    refs += [BENCH / (name + ".json") for name in INPUTS]
    if getattr(args, "ema_decay", 0.991) != 0.991:
        refs.append(BENCH / "slow-average.md")
    if getattr(args, "consistency_weight", 0):
        refs += [BENCH / "consistency.md", Path("neural_decoder/survey_consistency.py")]
    if getattr(args, "background_rate", 0):
        refs += [BENCH / "backgrounds.md", Path("neural_decoder/receiver_background.py")]
    if getattr(args, "mark_context", None):
        refs += [BENCH / "mark-context.md", Path("neural_decoder/mark_context.py")]
    if getattr(args, "history_rate", 0):
        refs += [
            BENCH / "history.md",
            Path("neural_decoder/survey_context.py"),
            Path(args.history_bank) / "index.json",
        ]
    if getattr(args, "lower_rate", 1.0) != 1.0:
        refs += [BENCH / "lower-layers.md", Path("neural_decoder/field5_rates.py")]
    if getattr(args, "path_weight", 0):
        refs += [BENCH / "concentration.md", Path("neural_decoder/path_concentration.py")]
    if getattr(args, "second_init", None):
        refs += [BENCH / "initialization.md", Path("neural_decoder/common_parent.py")]
    if getattr(args, "gap_weight", 0):
        refs += [BENCH / "reviewed-gaps.md", Path("neural_decoder/reviewed_gaps.py")]
        if Path("neural_decoder/survey_objectives.py") not in refs:
            refs.append(Path("neural_decoder/survey_objectives.py"))
    if getattr(args, "neighbor_weight", 0):
        refs += [BENCH / "neighbors.md", Path("neural_decoder/morse_neighbors.py")]
    if getattr(args, "pause_rate", 0):
        refs.append(BENCH / "word-pauses.md")
        refs += [
            Path("neural_decoder") / (name + ".py")
            for name in ("survey_spacing", "survey_synthetic", "field5_audio", "survey_rhythm")
        ]
    if getattr(args, "burst_rate", 0):
        refs.append(BENCH / "short-bursts.md")
        refs += [
            Path("neural_decoder") / (name + ".py")
            for name in ("survey_bursts", "survey_synthetic", "field5_audio", "survey_rhythm")
        ]
    refs += [
        Path("benchmarks/receiver-views") / (name + ".json")
        for name in (
            "new-20m-train",
            "new-20m-remaining",
            "new-40m-train",
            "contest-reference",
            "contest-sources",
        )
    ]
    refs += [
        Path("benchmarks/continuous-field") / (name + ".json") for name in ("train", "sources")
    ]
    refs += [
        Path("benchmarks/local-carriers") / (name + ".json")
        for name in ("new-20m-train", "new-40m-train")
    ]
    refs += sorted(Path("recordings").glob("noise_*.wav"))
    refs += [folder / "lock.json" for folder in args.surveys]
    if getattr(args, "withhold", None):
        refs.append(Path(args.withhold))
    if args.arm in ("coverage", "balanced", "inventory"):
        refs += [BENCH / p for p in ("receiver-study.md", "coverage.md", "hdsdr-synthesis.json")]
    if args.arm == "inventory":
        refs += [BENCH / "inventory.md", Path("neural_decoder/inventory.py")]
    if any(getattr(args, k, 0) for k in ("carrier_weight", "space_weight", "receiver_noise")):
        refs.append(BENCH / "objectives.md")
        if Path("neural_decoder/survey_objectives.py") not in refs:
            refs.append(Path("neural_decoder/survey_objectives.py"))
    if getattr(args, "edge_rate", 0):
        refs += [BENCH / "edges.md", Path("neural_decoder/crop_edges.py")]
    if getattr(args, "switch_rate", 0):
        refs += [BENCH / "switches.md", Path("neural_decoder/survey_switches.py")]
        if Path("neural_decoder/survey_objectives.py") not in refs:
            refs.append(Path("neural_decoder/survey_objectives.py"))
    if getattr(args, "tempo_rate", 0):
        refs += [BENCH / "tempo.md", Path("neural_decoder/survey_tempo.py")]
        if Path("neural_decoder/survey_objectives.py") not in refs:
            refs.append(Path("neural_decoder/survey_objectives.py"))
    if getattr(args, "warp_rate", 0):
        refs += [
            BENCH / "warped.md",
            Path("neural_decoder/field_warp.py"),
            Path("neural_decoder/hybrid_audio.py"),
        ]
    if getattr(args, "reception_rate", 0) or getattr(args, "warp_rate", 0):
        refs += [BENCH / "reception.md", Path("neural_decoder/field_reception.py")]
        tempo_path = Path("neural_decoder/survey_tempo.py")
        if tempo_path not in refs:
            refs.append(tempo_path)
    if getattr(args, "competitor_rate", 0) or getattr(args, "reception_rate", 0):
        refs += [BENCH / "competition.md", Path("neural_decoder/survey_competitor.py")]
        for item in ("survey_switches", "survey_objectives"):
            file = Path("neural_decoder") / (item + ".py")
            if file not in refs:
                refs.append(file)
    if getattr(args, "preload_intervals", None):
        refs += [
            Path(args.preload_intervals) / "index.json",
            Path("neural_decoder/interval_cache.py"),
        ]
    if getattr(args, "preload_donors", None):
        refs += [Path(args.preload_donors) / "index.json", Path("neural_decoder/donor_cache.py")]
    return {p.as_posix(): sha256(p) for p in refs}


def training_stream(batches, start, args):
    """Read in step order, with at most one pending CPU batch.

    Only the producer advances the sampler, exposure counters and pitch guide.
    Drain at every checkpoint so the usage ledger ends on the exact saved step.
    """
    prefetch = getattr(args, "prefetch", False)

    def prepare(step):
        batch = batches.next(step)
        annotations = None
        if args.carrier_weight and batch[0] in ("survey", "hard"):
            annotations = tuple(batches.carrier_targets.batch)
        if getattr(args, "consistency_weight", 0) and batch[0] in ("survey", "hard"):
            annotations = annotations, batches.reference_features
        return batch, annotations

    future = None
    with ThreadPoolExecutor(max_workers=1) as pool:
        for step in range(start + 1, args.steps + 1):
            block, annotations = future.result() if future else prepare(step)
            future = None
            if prefetch and step < args.steps and step % args.save_every and step % 300:
                future = pool.submit(prepare, step + 1)
            yield step, block, annotations


def average_for(model, decay, prior=None):
    """Resume the running weight average without changing its time constant."""
    if not 0 < decay < 1:
        raise ValueError("Use a decay strictly between zero and one")
    if prior is not None and prior["args"].get("ema_decay", 0.991) != decay:
        raise ValueError("Resume changed ema_decay")
    return MovingAverage(model, decay, prior["ema"] if prior is not None else None)


def train(args):
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    args.parent_sha256 = sha256(args.init)
    args.reference_sha256 = reference_paths(args)
    prior = load_checkpoint(args.resume or args.init)
    if getattr(args, "second_init", None):
        from neural_decoder.common_parent import initialize

        args.second_sha256 = sha256(args.second_init)
        if args.second_sha256 == args.parent_sha256:
            raise ValueError("Expected distinct parent checkpoints")
        if not args.resume:
            prior["model_state_dict"] = initialize(
                prior, load_checkpoint(args.second_init), args.initial_fraction
            )
    args.profile = prior["profile"]
    if getattr(args, "mark_context", None):
        expected = "receiver-" + args.mark_context
        # The matched control transfers the original receiver into quiet
        # level control at step zero. Allow the same transfer here.
        transfer = (
            not args.resume
            and getattr(args, "quiet_control", False)
            and args.profile in ("receiver", "receiver-level", "receiver-quiet")
        )
        if not transfer and args.profile not in ("receiver-quiet", expected):
            raise ValueError("Mark context starts from the calibrated low-level receiver")
        args.profile = expected
    elif getattr(args, "level_control", False) or getattr(args, "quiet_control", False):
        if args.profile not in ("receiver", "receiver-level", "receiver-quiet"):
            raise ValueError("Level control requires the receiver without additional lookahead")
        args.profile = (
            "receiver-quiet" if getattr(args, "quiet_control", False) else "receiver-level"
        )
    if (
        args.profile
        not in (
            "receiver",
            "receiver-future",
            "receiver-level",
            "receiver-quiet",
            "receiver-history",
            "receiver-aperture",
        )
        or prior["catalog_sha256"] != ORIGINAL
    ):
        raise ValueError("Expected registered wide single acoustic weights and pinned original")
    model = make_model(args.profile, prior["model_state_dict"]).to(device)
    if device.type == "cuda" and torch.version.hip:
        model.to(memory_format=torch.channels_last)
        for layer in model.encoder.layers:
            layer.conv.depthwise_nhwc = True
    model.train()
    batches = Batches(args, model)
    if getattr(args, "mark_context", None):
        from neural_decoder.mark_context import parameters

        groups = parameters(model, args.mark_rate)
    else:
        groups = learning_groups(model, getattr(args, "lower_rate", 1.0))
    opt = torch.optim.AdamW(
        groups,
        lr=args.lr,
        weight_decay=0.01,
        foreach=device.type == "cuda",
    )
    avg = average_for(model, args.ema_decay, prior if args.resume else None)
    start = 0
    if args.resume:
        original = prior["args"]
        for name, default in (
            ("frame_budget", 2048),
            ("cycles", 1),
            ("save_every", 1500),
            ("risk_weight", 0.0),
            ("carrier_weight", 0.0),
            ("space_weight", 0.0),
            ("receiver_noise", 0.0),
            ("edge_rate", 0.0),
            ("switch_rate", 0.0),
            ("tempo_rate", 0.0),
            ("competitor_rate", 0.0),
            ("reception_rate", 0.0),
            ("warp_rate", 0.0),
            ("burst_rate", 0.0),
            ("pause_rate", 0.0),
            ("consistency_weight", 0.0),
            ("background_rate", 0.0),
            ("history_rate", 0.0),
            ("mark_context", None),
            ("mark_rate", 1.0),
            ("silence_history", False),
            ("path_weight", 0.0),
            ("neighbor_weight", 0.0),
            ("gap_weight", 0.0),
            ("initial_fraction", 0.0),
            ("lower_rate", 1.0),
        ):
            if original.get(name, default) != getattr(args, name, default):
                raise ValueError("Resume changed " + name)
        for name in (
            "seed",
            "arm",
            "steps",
            "parent_sha256",
            "second_sha256",
            "reference_sha256",
            "extra_sha256",
            "history_sha256",
            "inventory_sha256",
            "lr",
            "profile",
        ):
            if original.get(name) != getattr(args, name, None):
                raise ValueError("Resume changed " + name)
        opt.load_state_dict(prior["optimizer"])
        torch.set_rng_state(prior["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(prior["cuda_rng"])
        start = prior["step"]
        batches.usage.update(prior["validation"]["training_usage"])
        if batches.survey:
            batches.survey.seen.update(prior["validation"]["survey_usage"])
    del prior
    print(
        json.dumps(
            dict(
                arm=args.arm,
                seed=args.seed,
                step=start,
                steps=args.steps,
                batches_per_cycle=getattr(args, "survey_batches", None),
                profile=args.profile,
                parent=args.parent_sha256,
                additional=getattr(args, "extra_sources", {}),
                removed=getattr(args, "extra_removed", {}),
            )
        ),
        flush=True,
    )
    losses = []
    acoustic = []
    if args.carrier_weight:

        def remember(module, inputs, output):
            acoustic.append(output[1:3])

        model.carrier.register_forward_hook(remember)
    t = time.perf_counter()
    for step, block, annotations in training_stream(batches, start, args):
        kind, (x, lengths, target, counts), examples, rows = block
        opt.zero_grad(set_to_none=True)
        progress = max(0, step - 160) / max(1, args.steps - 160)
        lr = args.lr * min(step / 160, 1) * (0.15 + 0.85 * (1 + math.cos(math.pi * progress)) / 2)
        set_rate(opt, lr)
        limits = torch.tensor([len(r[0]) for r in rows], device=device)
        reference = None
        if getattr(args, "consistency_weight", 0) and kind in ("survey", "hard"):
            from neural_decoder.survey_consistency import consistency, predict_reference

            annotations, paired = annotations
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                reference = predict_reference(model, paired.to(device), limits)
        acoustic.clear()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model.forward_features(x.to(device), limits)[0]
        rng = seed_for(args.seed, step, 9)
        if examples:
            loss = partial_ctc(logits, examples)
            if getattr(args, "gap_weight", 0):
                from neural_decoder.reviewed_gaps import contrast as gap_loss

                loss = loss + args.gap_weight * gap_loss(
                    logits, examples, seed_for(args.seed, step, 182)
                )
        else:
            loss = F.ctc_loss(
                logits.float(), target.to(device), lengths, counts, reduction="sum"
            ) / max(1, sum(counts))
        if getattr(args, "path_weight", 0):
            from neural_decoder.path_concentration import path_cost

            concentrated = path_cost(
                logits,
                2.0,
                examples=examples,
                target=target.to(device),
                lengths=lengths,
                counts=counts,
            )
            loss = torch.lerp(loss, concentrated, args.path_weight)
        if not examples:
            if reference is not None:
                loss = loss + args.consistency_weight * consistency(
                    logits, reference, lengths, counts
                )
            risk = 0.2 if args.arm == "risk" else getattr(args, "risk_weight", 0.0)
            if risk:
                loss = loss + risk * string_risk(logits, lengths, [row[1] for row in rows], rng)
            if args.space_weight:
                from neural_decoder.survey_objectives import contrast

                loss = loss + args.space_weight * contrast(
                    logits, lengths, [row[1] for row in rows], seed_for(args.seed, step, 22)
                )
            if getattr(args, "neighbor_weight", 0):
                from neural_decoder.morse_neighbors import contrast as neighbor_loss

                loss = loss + args.neighbor_weight * neighbor_loss(
                    logits, lengths, [row[1] for row in rows], seed_for(args.seed, step, 130)
                )
            if args.carrier_weight and kind in ("survey", "hard"):
                if len(acoustic) != 1:
                    raise ValueError("Expected one acoustic projection")
                loss = loss + args.carrier_weight * batches.carrier_targets.loss(
                    *acoustic[0], annotations=annotations
                )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 3.0, error_if_nonfinite=True, foreach=device.type == "cuda"
        )
        opt.step()
        avg.update()
        losses.append(float(loss.detach()))
        if step % 25 == 0 or step == start + 1 or step == args.steps:
            print(
                json.dumps(
                    dict(
                        step=step,
                        kind=kind,
                        loss=float(np.mean(losses)),
                        lr=lr,
                        steps_per_second=len(losses) / max(1e-6, time.perf_counter() - t),
                    )
                ),
                flush=True,
            )
            losses.clear()
            t = time.perf_counter()
        if step % args.save_every == 0 or step == args.steps:
            with avg.apply():
                checkpoint(args.out / f"ema-{step}.pt", model, args, step, batches.report())
        if step % 300 == 0 or step == args.steps:
            checkpoint(
                args.out / "last.pt",
                model,
                args,
                step,
                batches.report(),
                optimizer=opt,
                rng=rng,
                ema=avg,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=ARMS, required=True)
    control = p.add_mutually_exclusive_group()
    control.add_argument("--level-control", action="store_true")
    control.add_argument("--quiet-control", action="store_true")
    p.add_argument("--cycles", type=int, default=1, help="Full survey cycles in the coverage arm")
    p.add_argument("--frame-budget", type=int, default=2048)
    p.add_argument("--save-every", type=int, default=1500)
    p.add_argument("--risk-weight", type=float, default=0.0)
    p.add_argument("--carrier-weight", type=float, default=0.0)
    p.add_argument("--space-weight", type=float, default=0.0)
    p.add_argument("--receiver-noise", type=float, default=0.0)
    p.add_argument("--edge-rate", type=float, default=0.0)
    p.add_argument("--switch-rate", type=float, default=0.0)
    p.add_argument("--tempo-rate", type=float, default=0.0)
    p.add_argument("--competitor-rate", type=float, default=0.0)
    p.add_argument("--reception-rate", type=float, default=0.0)
    p.add_argument("--warp-rate", type=float, default=0.0)
    p.add_argument("--burst-rate", type=float, default=0.0)
    p.add_argument("--pause-rate", type=float, default=0.0)
    p.add_argument("--consistency-weight", type=float, default=0.0)
    p.add_argument("--path-weight", type=float, default=0.0)
    p.add_argument("--neighbor-weight", type=float, default=0.0)
    p.add_argument("--gap-weight", type=float, default=0.0)
    p.add_argument("--second-init", type=Path)
    p.add_argument("--initial-fraction", type=float, default=0.0)
    p.add_argument("--background-rate", type=float, default=0.0)
    p.add_argument("--history-rate", type=float, default=0.0)
    p.add_argument("--mark-context", choices=("history", "aperture"))
    p.add_argument("--mark-rate", type=float, default=1.0)
    p.add_argument("--history-bank", type=Path)
    p.add_argument("--silence-history", action="store_true")
    p.add_argument(
        "--lower-rate", type=float, default=1.0, help="Relative rate of the lower acoustic layers"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--catalog", type=Path, default=ROOT / "dec06/corpus.json")
    p.add_argument("--marks", type=Path, default=Path("runs/v3-marks.json"))
    p.add_argument("--init", type=Path, required=True)
    p.add_argument("--surveys", type=Path, nargs="*", default=[])
    p.add_argument("--withhold", type=Path, help="Sealed spot check exclusions for later studies")
    p.add_argument("--bank", type=Path, help="Optional checked train-only PCM cache")
    p.add_argument("--preload-intervals", type=Path, help="Verified continuous training WAV bank")
    p.add_argument("--preload-donors", type=Path, help="Verified original training PCM bank")
    p.add_argument(
        "--preload-pcm", action="store_true", help="Read and check the entire bank in RAM"
    )
    p.add_argument(
        "--prefetch", action="store_true", help="Prepare the next batch during training"
    )
    p.add_argument(
        "--cache", type=Path, default=Path.home() / ".local/share/cw-field-cache/receiver-band"
    )
    p.add_argument("--resume", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", type=int, default=4500)
    p.add_argument("--seed", type=int, default=586132)
    p.add_argument("--lr", type=float, default=0.000009)
    p.add_argument("--ema-decay", type=float, default=0.991)
    args = p.parse_args()
    if args.preload_pcm and not args.bank:
        p.error("Preloading requires a checked PCM bank")
    if args.save_every < 1 or args.cycles < 1 or not 0 <= args.risk_weight <= 1:
        p.error("Invalid checkpoint interval, cycle count or risk weight")
    if args.arm != "coverage" and args.cycles != 1:
        p.error("Use --cycles only for coverage training")
    if not 0.0 <= args.path_weight <= 1.0:
        p.error("Use a path concentration weight in [0, 1]")
    if args.second_init or args.initial_fraction:
        if (
            not args.second_init
            or args.arm not in ("balanced", "inventory")
            or not 0 < args.initial_fraction < 1
        ):
            p.error("Use a second parent and an initial fraction in (0, 1) for a continuation")
    if args.gap_weight and (
        not 0 <= args.gap_weight <= 1 or args.arm not in ("balanced", "inventory")
    ):
        p.error("Use a reviewed gap weight in [0, 1] in balanced or inventory training")
    if args.neighbor_weight and (
        not 0 <= args.neighbor_weight <= 1 or args.arm not in ("balanced", "inventory")
    ):
        p.error("Use a neighbor weight in [0, 1] in balanced or inventory training")
    if not 0.0 <= args.lower_rate <= 3.0:
        p.error("Use a lower-layer rate multiplier in [0, 3]")
    if args.mark_context or args.mark_rate != 1:
        if (
            not args.mark_context
            or args.level_control
            or args.lower_rate != 1
            or not 0 < args.mark_rate <= 100
        ):
            p.error("Mark context needs its own learning rate and the low-level receiver")
    if args.background_rate and (args.arm != "balanced" or not 0 <= args.background_rate <= 1):
        p.error("Use a valid negative replay probability during balanced refinement")
    if args.history_rate or args.history_bank or args.silence_history:
        if (
            args.arm != "balanced"
            or not 0 < args.history_rate <= 1
            or not args.history_bank
            or not args.bank
            or not args.surveys
        ):
            p.error(
                "Use both train-only banks and a history rate in (0, 1] in balanced refinement"
            )
    if args.consistency_weight and (
        args.arm not in ("balanced", "inventory", "coverage")
        or not 0 < args.consistency_weight <= 1
        or not (args.receiver_noise or args.competitor_rate)
        or args.edge_rate
    ):
        p.error("Paired training requires added noise or rivals and identical key boundaries")
    if args.switch_rate and (args.arm != "balanced" or not 0 <= args.switch_rate <= 1):
        p.error("Use a valid sender-switch probability in balanced refinement")
    if args.pause_rate and (
        not 0 < args.pause_rate <= 1
        or args.arm not in ("balanced", "coverage", "inventory")
        or args.burst_rate
    ):
        p.error("Vary full-length word pauses separately with surveyed timing donors")
    if args.burst_rate and (
        args.arm not in ("balanced", "coverage", "inventory") or not 0 <= args.burst_rate <= 1
    ):
        p.error("Use a valid short-passage probability with surveyed timing donors")
    if args.warp_rate and (
        args.reception_rate
        or args.arm not in ("balanced", "coverage", "inventory")
        or not 0 < args.warp_rate <= 1
    ):
        p.error("Use one training reception type with a valid rate")
    if args.reception_rate and (
        args.arm not in ("balanced", "coverage", "inventory") or not 0 <= args.reception_rate <= 1
    ):
        p.error("Use alternate receptions only with training arms that revisit original clips")
    if args.ema_decay != 0.991 and args.arm not in ("balanced", "coverage", "inventory"):
        p.error("Keep the registered averaging schedule for matched training")
    if args.tempo_rate and (
        args.arm not in ("balanced", "inventory", "coverage")
        or not 0 <= args.tempo_rate <= 1
        or args.edge_rate
    ):
        p.error("Use tempo changes in the survey studies with full keys and no edge cuts")
    if args.edge_rate and (
        args.arm != "balanced" or args.carrier_weight or not 0 <= args.edge_rate <= 1
    ):
        p.error(
            "Use partial keys only for balanced refinement without time-aligned carrier supervision"
        )
    if args.competitor_rate and (
        args.arm not in ("balanced", "inventory", "coverage")
        or not 0 <= args.competitor_rate <= 1
    ):
        p.error("Invalid probability or arm for a competing training signal")
    if not all(
        0 <= k <= 1 for k in (args.space_weight, args.carrier_weight, args.receiver_noise)
    ):
        p.error("Training perturbation probabilities and weights must be in [0, 1]")
    if any((args.space_weight, args.carrier_weight, args.receiver_noise)) and args.arm not in (
        "inventory",
        "balanced",
        "coverage",
    ):
        p.error("Keep the matched comparisons unchanged")
    if args.arm not in ("coverage", "balanced", "inventory") and (
        args.risk_weight or args.frame_budget != 2048
    ):
        p.error("Keep registered loss and batch sizes for the other trials")
    args.out.mkdir(exist_ok=True, parents=True)
    with FileLock(str(args.out / "training.lock"), timeout=0):
        train(args)


if __name__ == "__main__":
    main()
