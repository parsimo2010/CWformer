"""Load the new reviews by original source clock, excluding guards, test and duplicate keys."""

import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import fft, signal

from neural_decoder.field_data import Clip, encode_reference, read_clip
from neural_decoder.rf_pairs import sha256
from neural_decoder.train_field import frame_bucket

ROOT = Path("runs/field5")
BENCH = Path("benchmarks/field5")
INPUTS = (
    "captures",
    "legacy-captures",
    "wide-captures",
    "public-captures",
    "external-captures",
    "noise-captures",
)
LOCAL = (
    "725c407e2a8e8a2aeac0d9b39e495eedae05077191c356bf8cac69e4638795e8",
    "5fead3790d9aa054a4e4298a5147d00f461cb485998aa39af3875ff1c4f3a6e9",
)


def read(path):
    return json.loads(path.read_bytes())


def ledger(path):
    with gzip.open(path, "rb") as f:
        yield from map(json.loads, f)


def sources(directory=BENCH):
    result = {}
    for name in INPUTS:
        for source in read(directory / (name + ".json")):
            key = source["sha256"]
            if key in result:
                raise ValueError("An original appears in multiple search packs")
            result[key] = source
    return result


def allocation(channel, registry):
    src = registry[channel["capture_sha256"]]
    left, right = channel["bounds_48k"]
    if channel["capture_file"] != src["file"] or channel["capture_sample_rate"] != src["rate"]:
        raise ValueError("Original clock or filename differs from survey")
    if not 0 <= left < right:
        raise ValueError("Source clock outside registry")
    splits = [
        name
        for a, b, name in src["partition"]
        if a * 48000 <= left * src["rate"] and right * src["rate"] < b * 48000 + src["rate"]
    ]
    if splits != [channel["split"]]:
        raise ValueError("Changed split or time window straddles a guard")
    if src["sha256"] in LOCAL and any(
        part[2] == "guard" and part[1] - part[0] != 60 * 48000 for part in src["partition"]
    ):
        raise ValueError("Guard changed")
    return splits[0]


def clip_record(record, clip):
    ch = record["channel"]
    m = clip["measurements"]
    if record["sample_rate"] != 8000 or ch["method"] != "find-cw-20261212":
        raise ValueError("Unrecognized receiver")
    return Clip(
        clip["id"],
        ch["capture_sha256"],
        ch["split"],
        clip["text"],
        8000,
        clip["end_frame"] - clip["start_frame"],
        clip["start_frame"],
        clip["end_frame"],
        clip["pcm_sha256"],
        tuple(clip["conditions"]),
        m.get("character_wpm"),
        m.get("snr_250hz_db"),
        m.get("element_jitter_pct"),
        ch["bounds_48k"][0] / 48000,
    )


def records(directory, registry):
    lock = read(directory / "lock.json")
    for key in ("catalog", "evidence"):
        if lock[key] != sha256(directory / (key + ".jsonl.gz")):
            raise ValueError("Reference digest mismatch")
    for record in ledger(directory / "catalog.jsonl.gz"):
        ch = record["channel"]
        allocation(ch, registry)
        if record["frames"] != (ch["bounds_48k"][1] - ch["bounds_48k"][0]) // 6:
            raise ValueError("Wrong render clock")
        for clip in record["clips"]:
            if not 0 <= clip["start_frame"] < clip["end_frame"] <= record["frames"]:
                raise ValueError("Clip leaves its reviewed recording")
            yield clip_record(record, clip), ch


class Previous:
    """Known CWformer training marks in the original IQ or audio time-frequency plane."""

    def __init__(self, registry):
        self.entries = defaultdict(list)
        self.alias = {
            v["event"]: k
            for k, v in registry.items()
            if v.get("event") and v["partition"][0][2] == "train"
        }
        paths = [
            Path("benchmarks/receiver-views") / (name + ".json")
            for name in (
                "new-20m-train",
                "new-20m-remaining",
                "new-40m-train",
                "contest-reference",
            )
        ]
        paths += [
            Path("benchmarks/local-carriers") / (name + "-train.json")
            for name in ("new-20m", "new-40m")
        ]
        paths.append(Path("benchmarks/continuous-field/train.json"))
        for p in paths:
            ref = read(p)
            for case in ref["cases"]:
                w = ref["reviewed_windows"][case["window"]]
                local = w["source"] in LOCAL
                origin = w["start_frame"] / 48000 if local else 0
                center = w["native_offset_hz"] - 700 if local else 0
                source = w["source"] if local else self.alias.get(w["source"])
                if not source:
                    continue
                for c in case["characters"]:
                    t0, t1 = origin + c["start"], origin + c["end"]
                    for second in range(math.floor(t0), math.floor(t1) + 1):
                        self.entries[source, second].append((t0, t1, center + c["pitch"]))

    def overlap(self, clip, ch):
        a = clip.render_start_seconds + clip.start / 8000
        b = clip.render_start_seconds + clip.end / 8000
        for second in range(math.floor(a), math.floor(b) + 1):
            for start, end, hz in self.entries[clip.capture, second]:
                if abs(hz - ch["offset_hz"]) <= 24 and min(b, end) - max(a, start) > 0.014:
                    return True
        return False


def translate(audio, delta):
    """Translate a receiver channel with its sidebands, preserving duration and keying speed."""
    if not delta:
        return audio
    n = len(audio)
    x = signal.hilbert(np.pad(audio, 128), N=fft.next_fast_len(n + 256))[128 : 128 + n]
    rot = np.exp(2j * np.pi / 8000 * delta * np.arange(n)).astype("F")
    return (x * rot).real.copy()


def is_difficult(c):
    return bool(set(c.tags) & {"slow", "fast", "low-snr", "uneven-elements", "varying-level"})


class SurveyAudio:
    """Length-bucketed shuffle without replacement, followed by repeat cycles and hard replay."""

    def __init__(self, folders, seed, previous_pcm=(), *, frame_budget=2048, withhold=None):
        registry = sources()
        covered = Previous(registry)
        self.rows = []
        self.reports = {}
        self.seen = Counter()
        self.seed = seed
        if not 2048 <= frame_budget <= 8192:
            raise ValueError("Survey frame budget must fit a complete reviewed window")
        self.frame_budget = frame_budget
        self.dropped = Counter()
        self.buckets = defaultdict(list)
        self.hard = defaultdict(list)
        seen = set(previous_pcm)
        pending = {}
        if withhold:
            withheld = read(withhold)["clips"]
            pending = {r["id"]: r for r in withheld}
            if not pending or len(pending) != len(withheld):
                raise ValueError("Empty or repeated spot check exclusions")
        for folder in folders:
            self.reports[str(folder)] = sha256(folder / "lock.json")
            for c, ch in records(folder, registry):
                if c.id in pending:
                    row = pending.pop(c.id)
                    if "split" in row and row["decision"] != "alternate-modulation":
                        raise ValueError("Only a modulation audit can exclude nontraining clips")
                    if (c.sha, c.text, c.split) != (
                        row["pcm_sha256"],
                        row["text"],
                        row.get("split", "train"),
                    ):
                        raise ValueError("Spot check exclusion changed")
                    self.dropped["interference" if "split" in row else "spot_check"] += 1
                    continue
                if c.split != "train":
                    continue
                if c.sha in seen:
                    self.dropped["same_pcm"] += 1
                    continue
                if covered.overlap(c, ch):
                    self.dropped["earlier_cwformer_training"] += 1
                    continue
                seen.add(c.sha)
                shape = frame_bucket((c.frames + 3840) // 80 + 1, 2048)
                feature = (folder, c, encode_reference(c.text, extended=True))
                self.buckets[shape].append(len(self.rows))
                if is_difficult(c):
                    self.hard[shape].append(len(self.rows))
                self.rows.append(feature)
        if pending:
            raise ValueError("Unmatched spot check exclusion")
        if not self.rows:
            raise ValueError("No eligible independently read training examples")
        self.identity = hashlib.sha256(
            "".join(c.sha for _, c, _ in self.rows).encode()
        ).hexdigest()
        self.by_source = Counter(c.capture for _, c, _ in self.rows)
        self.cycle = -1
        self.batches = []
        self.bank = None

    def use_bank(self, directory):
        from neural_decoder.survey_cache import Bank

        self.bank = Bank(directory, self.identity, [c for _, c, _ in self.rows])

    def plan(self, cycle):
        rng = np.random.default_rng([self.seed, cycle, 2186])
        self.batches = []
        for shape, indices in sorted(self.buckets.items()):
            indices = rng.permutation(indices)
            budget = getattr(self, "frame_budget", 2048)
            size = min(14 if budget == 2048 else 36, max(1, budget // shape))
            for i in range(0, len(indices), size):
                self.batches.append((shape, indices[i : i + size]))
        rng.shuffle(self.batches)
        self.cycle = cycle

    def draw(
        self, cursor, rng, front, *, augment=True, repeat_hard=False, perturb=None, crop=None
    ):
        if self.cycle == -1:
            self.plan(0)
        cycle, index = divmod(cursor, len(self.batches))
        if cycle != self.cycle:
            self.plan(cycle)
        shape, indices = self.batches[index]
        if repeat_hard and self.hard.get(shape):
            pool = self.hard[shape]
            indices = rng.choice(pool, len(indices), replace=len(indices) > len(pool))
        result = []
        for i in indices:
            folder, c, label = self.rows[i]
            audio = self.bank.read(i, c) if self.bank else read_clip(folder, c)
            delta = 0.0
            if augment and rng.random() < 0.66:
                delta = rng.uniform(-237, 225)
                audio = translate(audio, delta)
            if perturb is not None:
                audio = perturb(audio, c, delta)
            if augment and rng.random() < 0.28:
                db = rng.uniform(-33, -3)
                audio *= np.float32(10 ** (db / 20))
            text = c.text
            if crop is not None:
                audio, label, text = crop(audio, c, label)
            result.append((front(audio, 8000), label, text))
            self.seen[c.capture] += 1
        return result, shape
