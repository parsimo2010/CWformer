"""Deterministic coverage of all earlier training intervals and the new survey."""

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np

from neural_decoder.continuous_training import RATE
from neural_decoder.train_field import frame_bucket


def pieces(part, limit=7 * RATE):
    """Preserve every confirmed quiet sample, keeping attention memory bounded."""
    if part.ends or part.tokens or part.stop <= part.start or limit <= 0:
        raise ValueError("Quiet parts only")
    n = (part.stop - part.start + limit - 1) // limit
    edges = [part.start + (part.stop - part.start) * i // n for i in range(n + 1)]
    return [replace(part, start=a, stop=b) for a, b in zip(edges, edges[1:])]


def bucket_schedule(ids, lengths, budget, rng):
    """Sample each complete original clip once, including long Morse exchanges."""
    buckets = defaultdict(list)
    if len(set(ids)) != len(ids) or len(ids) != len(lengths):
        raise ValueError("Repeated or missing training row")
    for index, size in zip(ids, lengths, strict=True):
        if not 1 <= size <= 4096:
            raise ValueError("Unexpected original length")
        buckets[frame_bucket(int(size), 4096)].append(int(index))
    result = []
    for size, group in sorted(buckets.items()):
        rng.shuffle(group)
        n = min(24, max(1, budget // size))
        for j in range(0, len(group), n):
            result.append(("original", size, tuple(group[j : j + n])))
    return result


def key(part):
    return (part.path.as_posix(), part.source, part.start, part.stop, part.tokens, part.ends)


class Inventory:
    """Shuffle one complete supervised inventory, interspersed with random augmentations.

    Step number is the only schedule cursor. A resumed job builds the same list and
    must present its digest. Counts in the checkpoint account for completed work.
    """

    def __init__(self, field, reviewed, survey, seed, budget):
        rng = np.random.default_rng([seed, 168560])
        self.expected = Counter()
        rows = []
        for groups in reviewed.groups.values():
            for group in groups:
                rows.extend(group)
        for part in reviewed.quiet:
            rows.extend(pieces(part))
        self.parts = tuple(rows)
        if len({key(p) for p in rows}) != len(rows):
            raise ValueError("Duplicated continuous supervision")
        ids = list(map(int, field.train_ids))
        plan = bucket_schedule(ids, field.train_lengths, budget, rng)
        for i in ids:
            c = field.clips[i]
            if c.split != "train":
                raise ValueError("Unregistered field exposure")
            self.expected["original:" + c.capture] += 1
            self.expected["original_count"] += 1
        for p in rows:
            self.expected["interval:" + p.source] += 1
            self.expected["interval_keyed"] += len(p.ends)
            self.expected["interval_count"] += 1
            if not p.ends:
                self.expected["confirmed_quiet_samples"] += p.stop - p.start
        sent = [i for i, p in enumerate(rows) if p.ends]
        quiet = [i for i, p in enumerate(rows) if not p.ends]
        rng.shuffle(sent)
        rng.shuffle(quiet)
        # Mix quiet periods among keyed intervals to avoid silent-only loss spikes.
        if not sent or len(sent) < 2 * len(quiet):
            raise ValueError("Unexpected proportion of confirmed quiet")
        for i in quiet:
            plan.append(("interval", None, (sent.pop(), i, sent.pop())))
        for index in range(0, len(sent), 3):
            plan.append(("interval", None, tuple(sent[index : index + 3])))
        survey.plan(0)
        if sorted(int(i) for _, indices in survey.batches for i in indices) != list(
            range(len(survey.rows))
        ):
            raise ValueError("Repeated or missing survey row")
        plan.extend([("survey", None, ())] * len(survey.batches))
        # One synthetic or hybrid update per four real updates.
        count = (len(plan) + 3) // 4
        plan.extend(
            (name, None, ())
            for name in rng.choice(
                ["echo", "measured", "spliced", "hybrid"], count, p=[0.53, 0.13, 0.2, 0.14]
            ).tolist()
        )
        rng.shuffle(plan)
        self.plan = plan
        self.counts = Counter(k for k, _, _ in plan)
        self.identity = hashlib.sha256(
            json.dumps(
                [
                    plan,
                    [field.clips[i].sha for i in ids],
                    [key(p) for p in rows],
                    survey.identity,
                ],
                ensure_ascii=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()

    def take(self, step):
        if not 1 <= step <= len(self.plan):
            raise ValueError("Inventory step outside plan")
        return self.plan[step - 1]

    def check(self, usage):
        if {k: usage[k] for k in self.expected} != dict(self.expected) or any(
            usage[k] != v for k, v in self.counts.items()
        ):
            raise ValueError("Incomplete exposure of original or continuous training recordings")
