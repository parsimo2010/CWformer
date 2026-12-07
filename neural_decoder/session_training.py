"""Confidence-filtered training pairs from time-reserved local RF recordings."""

import argparse
import itertools
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np
import soundfile as sf
import torch
from scipy import signal

from neural_decoder.field_data import Features, decode_token, encode_reference
from neural_decoder.greedy_receiver import acoustic_model
from neural_decoder.rf_pairs import sha256
from neural_decoder.train_field import normalize, pack


def training_survey(folder):
    survey = json.loads((folder / "survey.json").read_bytes())
    rate = survey["sample_rate"]
    stop = survey["original_frames"] * 3 // 4 - 60 * rate
    if survey["split"] != "train" or survey["source_bounds"] != [0, stop]:
        raise ValueError(
            "Only training audio strictly before the reserved time boundary is eligible"
        )
    for row in survey["channels"].values():
        if (
            row["source"] != survey["source"]
            or not 0 <= row["start_frame"] < row["end_frame"] <= stop
        ):
            raise ValueError("RF window crosses the training boundary")
    return survey


def segments(narrow):
    # Pick cropping boundaries in sustained key-up intervals where possible.
    z = narrow * np.exp(-2j * np.pi * 700 * np.arange(len(narrow)) / 8000)
    envelope = abs(signal.resample_poly(z, 1, 40))
    level = signal.sosfiltfilt(signal.butter(3, 32, fs=200, output="sos"), envelope)
    lo, hi = np.percentile(level, [12, 84])
    low = level < lo + 0.30 * (hi - lo)
    edges = np.flatnonzero(np.r_[True, np.diff(low), True])
    centers = [
        (a + b) * 20 for a, b in itertools.pairwise(edges) if low[a] and b - a >= 30
    ]
    first = 0
    while len(narrow) - first > 10 * 8000:
        good = [x for x in centers if first + 3.0 * 8000 < x < first + 9.1 * 8000]
        cutoff = (
            min(good, key=lambda x: abs(x - first - 6.5 * 8000))
            if good
            else first + 7 * 8000
        )
        yield first, int(cutoff)
        first = int(cutoff)
    if len(narrow) - first >= 2400:
        yield first, len(narrow)


def copy(log_probs):
    ids = log_probs.argmax(-1)
    tokens, belief = [], []
    for tok, group in itertools.groupby(enumerate(ids), key=lambda entry: entry[1]):
        if tok:
            peak = max(log_probs[i, tok] for i, _ in group)
            tokens.append(decode_token(tok))
            if tok != 1:
                belief.append(float(peak))
    return normalize("".join(tokens)), belief


@torch.inference_mode()
def transcribe(model, front, examples):
    prepared = [(front(x, 8000), [], "") for x in examples]
    batch, lengths, _, _ = pack(prepared, align=16)
    scores = model.forward_features(batch)[0].transpose(0, 1).cpu().numpy()
    return [copy(post[:n]) for post, n in zip(scores, lengths)]


def verify_view(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"RF render changed: {path}")
    audio, rate = sf.read(path, dtype="float32")
    if rate != 8000 or audio.ndim != 1:
        raise ValueError("Training view must be 8 kHz mono")
    return audio


def prepare(folder, checkpoint, out):
    survey = training_survey(folder)
    model = acoustic_model(checkpoint)
    front = Features(model.config.mel)
    intermediate = signal.butter(4, [595, 805], fs=8000, btype="bandpass", output="sos")
    examples, rejected, beds = [], {}, []
    for number, (name, row) in enumerate(survey["channels"].items(), 1):
        noisy = verify_view(folder / "blind" / row["path"], row["reader_sha256"])
        clean = verify_view(folder / "narrow" / row["path"], row["narrow_sha256"])
        if len(noisy) != len(clean):
            raise ValueError("Training receiver views are time-misaligned")
        medium = signal.sosfiltfilt(intermediate, noisy).astype("float32")
        windows = list(segments(clean))
        estimates = []
        for i in range(0, len(windows), 4):
            block = windows[i : i + 4]
            views = [v[a:b] for a, b in block for v in (clean, medium)]
            estimates.extend(transcribe(model, front, views))
        for (a, b), (first, p), (second, q) in zip(
            windows, estimates[::2], estimates[1::2], strict=True
        ):
            probs = p + q
            reason = "accepted"
            if not first and not second:
                reason = "both_empty"
                beds.append({"channel": name, "start": a, "stop": b})
            elif first != second:
                reason = "receiver_disagreement"
            elif min(len(p), len(q)) < 2:
                reason = "less_than_two_keyed_characters"
            elif np.mean(probs) < np.log(0.88) or min(probs) < np.log(0.55):
                reason = "low_acoustic_confidence"
            if reason == "accepted":
                # Validate labels through the same encoding used by real-field training.
                encode_reference(first, extended=True)
                examples.append(
                    {
                        "channel": name,
                        "start": a,
                        "stop": b,
                        "text": first,
                        "confidence": float(np.exp(np.mean(probs))),
                        "lowest": float(np.exp(min(probs))),
                        "source_start_frame": row["start_frame"] + 6 * a,
                        "source_end_frame": min(
                            row["end_frame"], row["start_frame"] + 6 * b
                        ),
                    }
                )
            else:
                rejected[reason] = rejected.get(reason, 0) + 1
        if number % 15 == 0:
            print(number, len(examples), rejected, flush=True)
    result = {
        "source": survey["source"],
        "source_bounds": survey["source_bounds"],
        "rate": 8000,
        "survey_sha256": sha256(folder / "survey.json"),
        "teacher": sha256(checkpoint),
        "label_type": "two-view acoustic pseudo-label",
        "examples": examples,
        "receiver_beds": beds,
        "rejected": rejected,
    }
    out.parent.mkdir(exist_ok=True, parents=True)
    temp = out.with_suffix(".partial")
    temp.write_bytes((json.dumps(result, separators=(",", ":")) + "\n").encode())
    temp.replace(out)
    print(len(examples), sum(len(x["text"]) for x in examples), len(beds), flush=True)


class SessionPool:
    def __init__(self, manifests):
        self.groups = []
        self.contest_groups = []
        self.beds = []
        self.negatives = []
        self.unlabeled_groups = []
        self.usage = Counter()
        self.frames_used = Counter()
        self.unique = defaultdict(set)
        self.usage_lock = Lock()
        for path in manifests:
            folder = path.parent
            data = json.loads(path.read_bytes())
            if data.get("format") == "reviewed-contest-audio-v1":
                locked = Path(__file__).resolve().parents[1] / "benchmarks/receiver-views/contest-sources.json"
                eligible = {r["id"]: r["sha256"] for r in json.loads(locked.read_bytes()) if r["split"] == "train"}
                if data["sources"] != eligible:
                    raise ValueError("Contest training requires the five registered training events")
                mapping = json.loads((folder / "map.json").read_bytes())
                groups = defaultdict(list)
                for name, checksum in data["windows"].items():
                    if sha256(folder / "blind" / (name + ".wav")) != checksum:
                        raise ValueError("Contest receiver audio changed")
                for example in data["examples"]:
                    name, source = example["channel"], example["source"]
                    parent = mapping[name]
                    if (source not in eligible or parent["source"] != source or name not in data["windows"]
                            or not 0 <= example["start"] < example["stop"] <= round((parent["end"] - parent["start"]) * 8000)):
                        raise ValueError("Contest training example outside its source event")
                    groups[source].append((folder, example))
                if set(groups) != set(eligible):
                    raise ValueError("Expected acoustic labels for every training event")
                self.contest_groups.extend(groups.values())
                continue
            survey = training_survey(folder)
            if (
                data["survey_sha256"] != sha256(folder / "survey.json")
                or data["source"] != survey["source"]
            ):
                raise ValueError(
                    "Additional training labels do not match the reserved RF partition"
                )
            from neural_decoder.receiver_consistency import windows

            spans = windows(survey["channels"])
            sequence = np.random.default_rng(int(survey["source"][:8], 16)).permutation(
                len(spans)
            )
            self.unlabeled_groups.append((folder, [spans[i] for i in sequence]))
            for name in survey["channels"]:
                ch = survey["channels"][name]
                for view, digest in (
                    ("blind", "reader_sha256"),
                    ("narrow", "narrow_sha256"),
                ):
                    if sha256(folder / view / ch["path"]) != ch[digest]:
                        raise ValueError(
                            "Additional training PCM differs from the acoustic labels"
                        )
            examples = []
            for r in data["examples"]:
                ch = survey["channels"][r["channel"]]
                if not (
                    0 <= r["start"] < r["stop"] <= round(ch["seconds"] * 8000) + 1
                    and ch["start_frame"]
                    <= r["source_start_frame"]
                    < r["source_end_frame"]
                    <= ch["end_frame"]
                ):
                    raise ValueError(
                        "Additional RF training interval crosses its parent"
                    )
                examples.append((folder, r))
            if examples:
                self.groups.append(examples)
            self.beds.extend((folder, r) for r in data["receiver_beds"])
            self.negatives.extend(
                (folder, r)
                for r in data["receiver_beds"]
                if r.get("label_type") == "independent negative"
                and r["stop"] - r["start"] >= 8000
            )
        if not self.groups:
            raise ValueError("No supported additional training text")

    @staticmethod
    @lru_cache(maxsize=40)
    def audio(folder, name, view):
        return sf.read(folder / view / (name + ".wav"), dtype="float32")[0]

    def bed_samples(self):
        # Distribute training-only receiver backgrounds over both time and original captures.
        bank = []
        tail = np.empty(0, np.float32)
        fade = np.linspace(0, 1, 200, dtype=np.float32)
        for root, r in self.beds[:: max(1, len(self.beds) // 150)]:
            part = self.audio(root, r["channel"], "blind")[r["start"] : r["stop"]]
            if len(part) < 8000:
                continue
            if len(tail):
                joint = tail[-len(fade) :] * (1 - fade) + part[: len(fade)] * fade
                tail = np.concatenate([tail[: -len(fade)], joint, part[len(fade) :]])
            else:
                tail = part.copy()
            if len(tail) >= 32 * 8000:
                bank.append(tail)
                tail = np.empty(0, np.float32)
        return bank

    def unlabeled(self, index):
        source = index % len(self.unlabeled_groups)
        folder, spans = self.unlabeled_groups[source]
        name, start, stop = spans[(index // len(self.unlabeled_groups)) % len(spans)]
        self.record(folder, "masked paired audio", name, start, stop)
        return tuple(
            self.audio(folder, name, view)[start:stop] for view in ("blind", "narrow")
        )

    def negative(self, rng):
        if not self.negatives:
            return None
        folder, span = self.negatives[rng.integers(len(self.negatives))]
        n = min(span["stop"] - span["start"], 40000)
        start = int(rng.integers(span["start"], span["stop"] - n + 1))
        self.record(folder, "independent negative", span["channel"], start, start + n)
        return self.audio(folder, span["channel"], "blind")[start : start + n]

    def record(self, folder, kind, channel, start, stop, source=None):
        key = (source or folder.parent.name, kind)
        with self.usage_lock:
            self.usage[key] += 1
            self.frames_used[key] += stop - start
            self.unique[key].add((channel, start, stop))

    def save_usage(self, path, step):
        rows = [
            {
                "capture": source,
                "use": k,
                "draws": n,
                "seconds": self.frames_used[source, k] / 8000,
                "distinct_crops": len(self.unique[source, k]),
            }
            for (source, k), n in sorted(self.usage.items())
        ]
        temp = path.with_suffix(".partial")
        temp.write_bytes(
            (json.dumps({"step": step, "rows": rows}, indent=2) + "\n").encode()
        )
        temp.replace(path)
        snapshots = path.parent / "session-usage-history"
        snapshots.mkdir(exist_ok=True)
        (snapshots / f"{step:05}.json").write_bytes(path.read_bytes())

    def example(self, seed, front, duration, return_clean):
        rng = np.random.default_rng(seed)
        limit = int((duration - 0.49) * 8000)

        def choose(budget):
            groups = self.groups
            if self.contest_groups and rng.random() < 0.5:
                groups = self.contest_groups
            by_source = [
                [(root, r) for root, r in group if r["stop"] - r["start"] <= budget]
                for group in groups
            ]
            by_source = [g for g in by_source if g]
            if not by_source:
                return None
            group = by_source[rng.integers(len(by_source))]
            verified = [
                (root, r)
                for root, r in group
                if r.get("label_type") == "independent literal"
            ]
            if verified and rng.random() < 0.65:
                group = verified
            root, r = group[rng.integers(len(group))]
            self.record(
                root,
                r.get("label_type", "two-view acoustic pseudo-label"),
                r["channel"],
                r["start"],
                r["stop"],
                source=r.get("source"),
            )
            pair = ("blind", "narrow" if r.get("clean_ok", True) else "blind")
            views = [
                self.audio(root, r["channel"], v)[r["start"] : r["stop"]] for v in pair
            ]
            return views[0], views[1], r["text"]

        row = choose(limit)
        if row is None:
            return None
        noisy, clean, text = row
        if rng.random() < 0.22:
            gap = int(rng.uniform(0.38, 0.9) * 8000)
            nxt = choose(limit - len(noisy) - gap)
            if nxt:
                empty = np.zeros(gap, np.float32)
                noisy = np.concatenate([noisy, empty, nxt[0]])
                clean = np.concatenate([clean, empty, nxt[1]])
                text += " " + nxt[2]
        training = (front(noisy, 8000), encode_reference(text, extended=True), text)
        return (*training, clean) if return_clean else training


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    prepare(args.train, args.checkpoint, args.out)


if __name__ == "__main__":
    main()
