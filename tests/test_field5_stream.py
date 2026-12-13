"""A single producer must preserve target order, group annotations and exact saves."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from neural_decoder.survey_objectives import CarrierTargets
from neural_decoder.train_field5 import training_stream


class Source:
    def __init__(self, start):
        self.cursor = start
        self.carrier_targets = SimpleNamespace(batch=[])

    def next(self, step):
        assert self.cursor + 1 == step
        self.cursor = step
        self.carrier_targets.batch.clear()
        self.carrier_targets.batch.append((step, step * 0.75))
        return ("hard" if step % 3 == 0 else "interval" if step % 3 == 1 else "survey", step)


@pytest.mark.parametrize("start", [0, 300, 425])
@pytest.mark.parametrize("prefetch", [False, True])
def test_stream(start, prefetch):
    cfg = SimpleNamespace(steps=705, carrier_weight=0.05, save_every=125, prefetch=prefetch)
    source = Source(start)
    rows = []
    for n, block, annotations in training_stream(source, start, cfg):
        if not n % 300 or not n % 125 or n == cfg.steps:
            assert source.cursor == n
        rows.append((n, block, annotations))
    assert [n for n, _, _ in rows] == list(range(start + 1, cfg.steps + 1))
    for n, (name, step), marks in rows:
        assert step == n
        assert marks == (None if name == "interval" else ((n, n * 0.75),))


def test_prefetch_annotated_loss():
    target = CarrierTargets.__new__(CarrierTargets)
    target.batch = [(np.array([[0.0, 0.13]]), 699.0)]
    key = torch.linspace(-1, 1, 100).reshape(1, 100)
    pitch = torch.zeros(1, 100, 112)
    value = target.loss(key, pitch)
    prior = tuple(target.batch)
    target.batch.clear()
    assert torch.equal(value, target.loss(key, pitch, annotations=prior))
    with pytest.raises(ValueError, match="mismatch"):
        target.loss(key, pitch)


def test_failure_in_future_reaches_trainer():
    cfg = SimpleNamespace(steps=305, carrier_weight=0, save_every=120, prefetch=True)

    def fail(step):
        if step == 303:
            raise ValueError("bad PCM")
        return "original", step

    stream = training_stream(SimpleNamespace(next=fail), 300, cfg)
    assert next(stream)[0] == 301
    assert next(stream)[0] == 302
    with pytest.raises(ValueError, match="PCM"):
        next(stream)
