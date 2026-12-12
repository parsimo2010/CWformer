from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neural_decoder.continuous_training import Interval
from neural_decoder.inventory import Inventory, bucket_schedule, pieces


def test_long_originals_are_covered_once():
    schedule = bucket_schedule(
        [1, 4, 5, 12], [88, 2048, 2123, 2385], 4096, np.random.default_rng(12)
    )
    assert sorted(i for _, _, ids in schedule for i in ids) == [1, 4, 5, 12]
    assert all(size * len(ids) <= 4096 for _, size, ids in schedule)
    assert sum(size == 3072 for _, size, ids in schedule) == 2
    with pytest.raises(ValueError):
        bucket_schedule([1, 1], [22, 23], 4096, np.random.default_rng(12))


def test_confirmed_quiet_preserves_every_frame():
    q = Interval(Path("anonymous.wav"), "a", 8021, 800002, (), ())
    parts = pieces(q)
    assert parts[0].start == q.start
    assert parts[-1].stop == q.stop
    assert all(a.stop == b.start for a, b in zip(parts, parts[1:]))
    assert max(p.stop - p.start for p in parts) <= 7 * 8000


def test_inventory_is_resumable_with_every_source_and_one_cycle():
    field = SimpleNamespace(
        train_ids=[0, 2],
        train_lengths=[911, 2201],
        clips=[
            SimpleNamespace(sha=str(i), capture="old", split="train" if i != 1 else "valid")
            for i in range(3)
        ],
    )
    rows = [Interval(Path("a.wav"), "z", i, i + 8, (2,), ((i + 6, 2),)) for i in range(14)]
    quiet = [Interval(Path("b.wav"), "y", 0, 60000, (), ())]
    reviewed = SimpleNamespace(groups={"g": (rows,)}, quiet=quiet)
    survey = SimpleNamespace(
        rows=[1, 2, 3], identity="id", plan=lambda i: None, batches=[(111, [1, 2]), (168, [0])]
    )

    def make(seed):
        return Inventory(field, reviewed, survey, seed, 4096)

    a = make(14)
    b = make(14)
    assert a.identity == b.identity and a.identity != make(15).identity
    assert a.expected["confirmed_quiet_samples"] == 60000
    assert a.expected["interval:z"] == 14
    assert a.expected["original_count"] == 2
    assert a.expected["interval_keyed"] == 14
    assert a.counts["survey"] == 2
    visits = Counter()
    for step in range(1, len(a.plan) + 1):
        k, _, ids = (a if step <= 4 else b).take(step)
        if k == "interval":
            assert any(a.parts[i].ends for i in ids)
            visits.update(ids)
    assert visits == Counter(range(16))
    usage = a.expected + a.counts
    a.check(usage)
    usage["original_count"] -= 1
    with pytest.raises(ValueError):
        a.check(usage)
    survey.batches[0] = (111, [0, 2])
    with pytest.raises(ValueError):
        make(14)
