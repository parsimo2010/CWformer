from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from neural_decoder.crop_edges import PartialEdges, mark_edges, take_edge
from neural_decoder.field_data import encode_reference


def test_cut_one_symbol_keeps_whole_prosigns_and_internal_spaces():
    wave = np.zeros(7000, dtype="f")
    target = encode_reference("E <SK> AT", extended=True)
    edges = [[(300, 500)], [(1100, 1500)], [(2100, 2500), (2900, 3300)], [(3800, 4900)]]
    x, y, t = take_edge(wave, target, edges, True, 400)
    assert t == "<SK> AT" and y == encode_reference(t, extended=True)
    assert len(x) == 6600
    x, y, t = take_edge(wave, target, edges, False, 4400)
    assert t == "E <SK> A" and y == encode_reference(t, extended=True)
    assert len(x) == 4400
    with pytest.raises(ValueError, match="outside"):
        take_edge(wave, target, edges, False, 2600)


def test_partial_mark_shares_no_unverified_edge_and_is_deterministic():
    data = PartialEdges.__new__(PartialEdges)
    data.edges = {"a": [[(100, 400)], [(800, 1400)], [(2250, 2520)]]}
    c = SimpleNamespace(id="a", text="E T E")
    labels = encode_reference(c.text, extended=True)
    audio = np.ones(3000, dtype="f")
    outcomes = []
    for _ in range(2):
        rng = np.random.default_rng(16522)
        usage = Counter()
        values = []
        for j in range(90):
            x, y, t = data.example(audio, c, labels, rng, usage, 0.55)
            assert t in (c.text, "E T", "T E")
            assert y == encode_reference(t, extended=True)
            assert (len(x) == len(audio)) == (t == c.text)
            values.append((len(x), t))
        assert min(usage["partial_first"], usage["partial_last"]) >= 5
        outcomes.append(values)
    assert outcomes[0] == outcomes[1]


def test_mark_guide_rejects_clock_disorder():
    guide = dict(relative=True, edges=[[[0.12, 0.32, "-"]], [[0.5, 0.6, "."]]])
    assert mark_edges(guide, 5600) == [[(960, 2560)], [(4000, 4800)]]
    with pytest.raises(ValueError, match="guide"):
        mark_edges(guide, 4100)
    with pytest.raises(ValueError, match="guide"):
        mark_edges(dict(guide, edges=guide["edges"][::-1]), 5600)
    with pytest.raises(ValueError, match="relative"):
        mark_edges(dict(guide, relative=False), 5600)
