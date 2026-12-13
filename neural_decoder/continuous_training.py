"""Train from measured excerpts while leaving neighboring, untranscribed CW unconstrained."""

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from neural_decoder.field_data import encode_reference
from neural_decoder.interval_cache import load_bank, registered
from neural_decoder.reviewed_training import split_review
from neural_decoder.rf_pairs import sha256
from neural_decoder.session_training import training_survey
from neural_decoder.source_marks import unique_source_marks

BENCH = Path("benchmarks/receiver-views")
CONVERSATIONS = Path("benchmarks/continuous-field")
RATE = 8000
STRIDE = 160  # Wide receiver emits every two 10 ms feature hops.
LAG = 9  # Place transcript boundaries 180 ms after their acoustic boundaries.


def read(path):
    return json.loads(path.read_bytes())


@dataclass(frozen=True)
class Interval:
    path: Path
    source: str
    start: int
    stop: int
    tokens: tuple
    ends: tuple


def review_sources(additional=False):
    for band, bundles in (
        ("new-20m", ["new-20m-train", "new-20m-remaining"]),
        ("new-40m", ["new-40m-train"]),
    ):
        folders = [
            (Path("runs") / band / "train", [BENCH / (b + ".json") for b in bundles])
        ]
        if additional:
            folders.append(
                (
                    Path("runs/local-carriers") / band,
                    [Path("benchmarks/local-carriers") / (band + "-train.json")],
                )
            )
        rows, windows = [], {}
        grouped = []
        for folder, references in folders:
            survey = training_survey(folder)
            local = {}
            for path in references:
                ref = read(path)
                if (
                    not ref["corpus"].endswith("-train")
                    or ref["source_bounds"] != survey["source_bounds"]
                    or ref["survey_sha256"] != sha256(folder / "survey.json")
                ):
                    raise ValueError(
                        "Local training reference crosses the reserved partition"
                    )
                rows.extend(ref["cases"])
                local.update(ref["reviewed_windows"])
            if (
                any(w != survey["channels"][key] for key, w in local.items())
                or windows.keys() & local.keys()
            ):
                raise ValueError(
                    "Reviewed local channel changed or duplicated a previous setting"
                )
            windows.update(local)
            grouped.append((folder, local))
        cases, _ = unique_source_marks(rows, windows, survey["sample_rate"])
        for folder, local in grouped:
            yield band, folder, local, [r for r in cases if r["window"] in local]
    for family, folder, ref_path, registry in [
        (
            "club",
            Path("runs/receiver-views/contests"),
            BENCH / "contest-reference.json",
            BENCH / "contest-sources.json",
        ),
        (
            "conversation",
            Path("runs/continuous-field/train"),
            CONVERSATIONS / "train.json",
            CONVERSATIONS / "sources.json",
        ),
    ]:
        registered = {r["id"] for r in read(registry) if r["split"] == "train"}
        ref = read(ref_path)
        if ref["reviewed_windows"] != read(folder / "map.json"):
            raise ValueError("Blind reading differs from training audio map")
        cases = [r for r in ref["cases"] if r["source"] in registered]
        windows = {
            k: w
            for k, w in ref["reviewed_windows"].items()
            if w["source"] in registered
        }
        if {w["source"] for w in windows.values()} != registered:
            raise ValueError("Incomplete registered training evidence")
        yield family, folder, windows, cases


class ReviewedIntervals:
    def __init__(self, additional=False, bank=None):
        groups = defaultdict(lambda: defaultdict(list))
        self.quiet = []
        sources = list(review_sources(additional))
        self.loaded = {} if bank is None else load_bank(bank, registered(sources), RATE)
        for family, folder, windows, cases in sources:
            for name, w in windows.items():
                path = folder / "blind" / (name + ".wav")
                if path not in self.loaded and sha256(path) != w.get("reader_sha256", w["sha256"]):
                    raise ValueError(f"Changed training PCM {path}")
            for row in cases:
                w = windows[row["window"]]
                if row["source"] != w["source"]:
                    raise ValueError("Training crop changed original")
                path = folder / "blind" / (row["window"] + ".wav")
                origin = round(w.get("start", 0) * RATE)
                if not row["characters"]:
                    start = round(row["start"] * RATE) - origin
                    stop = round(row["end"] * RATE) - origin
                    if stop - start >= RATE:
                        self.quiet.append(
                            Interval(path, row["source"], start, stop, (), ())
                        )
                    continue
                for part in split_review(row):
                    first, last = part["start"], part["stop"]
                    keys = [
                        k
                        for k in row["characters"]
                        if first <= round(k["end"] * RATE) <= last
                    ]
                    tokens = tuple(encode_reference(part["text"], extended=True)[1:-1])
                    ends = tuple(
                        (
                            round(k["end"] * RATE) - origin,
                            encode_reference(k["symbol"], extended=True)[1],
                        )
                        for k in keys
                    )
                    if tuple(i for i in tokens if i != 1) != tuple(i for _, i in ends):
                        raise ValueError(f"Timed text mismatch for {row['id']}")
                    groups[family][row["source"]].append(
                        Interval(
                            path,
                            row["source"],
                            first - origin,
                            last - origin,
                            tokens,
                            ends,
                        )
                    )
        self.groups = {
            name: tuple(sources.values()) for name, sources in groups.items()
        }
        if len(self.groups) != 4 or not self.quiet:
            raise ValueError(
                "Expected the two local partitions, club contests, conversations and real negatives"
            )
        self.families = tuple(self.groups)
        self.counts = {
            f: {s[0].source: len(s) for s in sessions}
            for f, sessions in self.groups.items()
        }

    def draw(self, rng):
        if rng.random() < 0.06:
            r = self.quiet[int(rng.integers(len(self.quiet)))]
            size = min(r.stop - r.start, int(rng.uniform(1, 5) * RATE))
            start = int(rng.integers(r.start, r.stop - size + 1))
            return Interval(r.path, r.source, start, start + size, (), ())
        sessions = self.groups[self.families[int(rng.integers(len(self.families)))]]
        session = sessions[int(rng.integers(len(sessions)))]
        return session[int(rng.integers(len(session)))]


@lru_cache(maxsize=64)
def audio(path):
    signal, rate = sf.read(path, dtype="float32")
    if rate != RATE or signal.ndim != 1:
        raise ValueError("Expected the native-clock review render at 8 kHz mono")
    return signal


def acoustic_example(part, front, history, signal=None):
    x = audio(part.path) if signal is None else signal
    if not 0 <= part.start < part.stop <= len(x) + 1:
        raise ValueError(f"Training interval outside the review window {part.path}")
    # Align the control and context arms on the same 20 ms output grid.
    origin = max(0, (part.start - history) // STRIDE * STRIDE)
    last = min(len(x), part.stop + (LAG + 3) * STRIDE)
    wave = x[origin:last]
    required = part.stop + (LAG + 3) * STRIDE - last
    if required > 0:
        wave = np.pad(wave, (0, required))
    elif not wave.flags.writeable:
        wave = wave.copy()
    features = front(wave, RATE, field=False)
    lower = math.ceil((part.start - origin) / STRIDE) + LAG
    upper = math.ceil((part.stop - origin) / STRIDE) + LAG
    ends = [(round((end - origin) / STRIDE), token) for end, token in part.ends]
    if not 0 <= lower < upper <= (len(features) + 1) // 2:
        raise ValueError("Partial CTC span exceeds acoustic context")
    return features, part.tokens, (lower, upper), ends


def partial_ctc(log_probs, examples, alternatives=None):
    """Marginalize optional edge spaces. Only reviewed frames participate in CTC."""
    segments, targets, owners, lengths, target_lengths = [], [], [], [], []
    for i, (_, tokens, (left, right), _) in enumerate(examples):
        segments.append(log_probs[left:right, i])
        spellings = [tokens] if alternatives is None else alternatives[i]
        variants = [
            y
            for spelling in spellings
            for y in (
                [spelling]
                if not spelling
                else [spelling, (1, *spelling), (*spelling, 1), (1, *spelling, 1)]
            )
        ]
        for y in variants:
            if len(y) + sum(a == b for a, b in zip(y, y[1:])) > right - left:
                continue
            targets.extend(y)
            owners.append(i)
            lengths.append(right - left)
            target_lengths.append(len(y))
        if not owners or owners[-1] != i:
            raise ValueError("Verified transcript does not fit its acoustic interval")
    scores = torch.nn.utils.rnn.pad_sequence(segments)
    devices = dict(device=scores.device, dtype=torch.long)
    nll = F.ctc_loss(
        scores[:, owners].float(),
        torch.tensor(targets, **devices),
        lengths,
        target_lengths,
        reduction="none",
    )
    by_row = [
        torch.logsumexp(-nll[[k for k, j in enumerate(owners) if j == i]], dim=0)
        for i in range(len(examples))
    ]
    return -torch.stack(by_row).sum() / max(1, sum(len(row[1]) for row in examples))
