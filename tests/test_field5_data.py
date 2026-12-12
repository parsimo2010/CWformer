from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from scipy import signal

from neural_decoder.field5_data import (
    LOCAL,
    SurveyAudio,
    allocation,
    sources,
    translate,
)
from neural_decoder.train_field5 import kind_for


def test_frozen_partition_boundaries_and_guard():
    registry = sources(Path(__file__).resolve().parents[1] / "benchmarks/field5")
    assert len(registry) == 98
    for h in LOCAL:
        src = registry[h]
        ranges = src["partition"]
        assert [x[2] for x in ranges] == ["train", "guard", "valid"]
        assert ranges[1][1] - ranges[1][0] == 60 * 48000
        ch = dict(capture_sha256=h, capture_sample_rate=48000, capture_file=src["file"])
        for start, end, split in ranges:
            assert allocation(dict(ch, bounds_48k=[start, end], split=split), registry) == split
        with pytest.raises(ValueError):
            allocation(dict(ch, bounds_48k=[ranges[2][0], ranges[2][1]], split="train"), registry)
        with pytest.raises(ValueError):
            allocation(
                dict(ch, bounds_48k=[ranges[0][1] - 1, ranges[0][1] + 1], split="train"), registry
            )


def test_cwformer_dates_remain_in_place():
    registry = sources(Path(__file__).resolve().parents[1] / "benchmarks/field5")
    assert Counter(v["partition"][0][2] for v in registry.values() if "family" in v) == dict(
        train=21, valid=3, test=17
    )
    assert (
        next(s["partition"] for s in registry.values() if "20261206_170425Z" in s["file"])[0][2]
        == "test"
    )


def test_epoch_is_complete_reproducible_and_without_replacement():
    sample = SurveyAudio.__new__(SurveyAudio)
    sample.seed = 5823
    sample.buckets = {96: list(range(30)), 336: list(range(30, 95)), 1440: list(range(95, 100))}

    def visit(i):
        sample.plan(i)
        for shape, indices in sample.batches:
            assert shape * len(indices) <= 2048
        return [c for _, j in sample.batches for c in j]

    original = visit(0)
    assert sorted(original) == list(range(100))
    assert visit(1) != original
    assert visit(0) == original


def test_matched_updates_and_real_control():
    for i in range(1, 151):
        b, m, r, c = [
            kind_for(586132, i, arm) for arm in ("base", "measured", "real", "combined")
        ]
        assert "survey" not in (b, m)
        assert (r == "survey") == (c == "survey")
        assert (b == "synthetic") == (r == "synthetic") == (m == "measured") == (c == "measured")
        if b != "synthetic" and c != "survey":
            assert b == m == r == c


def test_pitch_augmentation_keeps_modulation_and_both_carriers():
    t = np.arange(8000) / 8000
    x = (np.cos(2 * np.pi * 700 * t) + 0.19 * np.cos(2 * np.pi * 780 * t)).astype("f")
    x[2600:4800] = 0
    y = translate(x, -140)
    freq, p = signal.periodogram(y, fs=8000)
    # The abrupt gap creates spectral skirts on the stronger station.
    # Check both local maxima and their relative amplitudes.
    for center in (560, 640):
        bins = np.flatnonzero(abs(freq - center) <= 20)
        assert freq[bins[p[bins].argmax()]] == center
    assert abs(np.sqrt(p[640] / p[560]) - 0.19) < 0.006
    assert np.mean(y[2800:4600] ** 2) < 0.00001
    assert abs(np.mean(x**2) - np.mean(y**2)) < 0.0001


@pytest.mark.parametrize("budget", [2048, 3072, 4096, 6144])
@pytest.mark.parametrize("cycles", [1, 2])
def test_coverage_including_partial_buckets_and_restarts(budget, cycles):
    from neural_decoder.train_field5 import coverage_steps

    sample = SurveyAudio.__new__(SurveyAudio)
    sample.seed = 400013
    sample.frame_budget = budget
    sample.buckets = {
        96: list(range(105)),
        480: list(range(105, 142)),
        1440: list(range(142, 147)),
    }
    sample.plan(0)
    count = len(sample.batches)
    steps = coverage_steps(count, cycles)
    visit = 0
    seen = []
    for step in range(1, steps + 1):
        if kind_for(sample.seed, step, "coverage") != "survey":
            continue
        epoch, i = divmod(visit, count)
        if i == 0:
            sample.plan(epoch)
        t, idx = sample.batches[i]
        assert t * len(idx) <= budget
        seen.extend(idx)
        visit += 1
    assert visit == count * cycles
    assert sorted(seen) == sorted(list(range(147)) * cycles)
    for epoch in range(cycles):
        sample.plan(epoch)
        assert [i for _, ix in sample.batches for i in ix] == seen[
            147 * epoch : 147 * (epoch + 1)
        ]


def test_final_training_report_rejects_source_imbalance():
    from types import SimpleNamespace

    from neural_decoder.train_field5 import Batches

    batch = Batches.__new__(Batches)
    batch.args = SimpleNamespace(arm="coverage", cycles=1, steps=5)
    batch.survey = SimpleNamespace(
        batches=list(range(3)), seen=Counter(a=2, b=4), by_source=Counter(a=2, b=4)
    )
    batch.usage = Counter(updates=5, survey=3)
    assert batch.report()["coverage"]["full_cycles"] == 1
    batch.survey.seen = Counter(a=1, b=5)
    with pytest.raises(ValueError):
        batch.report()
