"""Boundary-only score changes and independent key-clock evidence."""

from types import SimpleNamespace

import pytest

from neural_decoder import verified_cw as cw
from neural_decoder.select_field5 import summarize
from neural_decoder.train_field import distance, normalize


@pytest.mark.parametrize(
    "raw, sides, expected",
    [
        ("C A B", ["left"], "A B"),
        ("EA B", ["left"], "A B"),
        ("YEA B", ["left"], "YEA B"),
        ("A B <", ["right"], "A B"),
        ("A B <SK>", ["right"], "A B"),
        ("AT B", ["left", "right"], "AT B"),
        ("T B", ["left"], "T B"),
        ("T A X B T", ["left", "right"], "A X B"),
        ("A X B", ["left", "right"], "A X B"),
        ("X A", ["left"], "X A"),
        ("A T", ["right"], "A T"),
        ("A B Z", ["left"], "A B Z"),
        ("T A B", [], "T A B"),
        ("A B XY", ["right"], "A B XY"),
        ("A B +", ["right"], "A B"),
    ],
)
def test_bounded(raw, sides, expected):
    text, changed = cw.bounded("A B", raw, sides)
    assert text == expected
    assert set(changed) <= set(sides)
    assert distance("A B", text) + len(normalize(raw)) - len(text) == distance(
        "A B", normalize(raw)
    )


def test_spaces_prosigns_and_missing_text():
    assert cw.bounded("=R", "E=R", {"left"}) == ("<BT>R", ("left",))
    assert cw.bounded("=R", "R", {"left"}) == ("R", ())
    assert cw.bounded("A", "T A T", ["left", "right"])[0] == "A"
    assert cw.bounded("A B", "", ["left", "right"]) == ("", ())
    assert cw.bounded("A B", "A Z B", ["left", "right"]) == ("A Z B", ())


def test_crossing_acoustic_energy_on_both_sides():
    assert cw.crossing([(0.0, 0.06)], 0.03, "left", 0.1)
    assert cw.crossing([(0, 0.02), (0.045, 0.06)], 0.03, "right", -0.06)
    assert not cw.crossing([(0.003, 0.03)], 0.015, "left", 0.1)
    assert not cw.crossing([(0, 0.009), (0.03, 0.07)], 0.02, "left", 0.15)
    assert not cw.crossing([(0.01, 0.09)], 0.05, "left", 0.115)
    assert not cw.crossing([(0.01, 0.09)], 0.091, "right", -0.05)
    with pytest.raises(ValueError):
        cw.crossing([(0.01, 0.04), (0.03, 0.06)], 0.02, "left", 0.2)


def test_reference_gate_and_reconciliation():
    rows = [
        dict(id="quiet", text="", characters=[]),
        dict(id="c", text="A <BT>", characters=[1, 2]),
        dict(id="x", text="NO", tags=["non-CW"]),
        dict(id="unread", text="?", characters=[]),
    ]
    rule = dict(
        references=cw.identity((x["id"], x["text"]) for x in rows),
        edges={"c": {"left": {"key": 4}}},
        excluded={"quiet": "empty", "x": "non-cw", "unread": "no verified marks"},
    )
    pred = dict(quiet="TE", c="K A =", x="", unread="A")
    new, old, changes = cw.paired("club", (None, rows, "assets"), pred, rule, summarize)
    assert new == dict(clips=1, characters=6, edits=0, cer=0.0)
    assert old["edits"] == 7 and old["clips"] == 4
    assert changes["counts"]["edge_edits"] == 2
    assert changes["counts"]["excluded_edits"] == 5
    assert changes["waivers"] == {"c": ["left"]}
    with pytest.raises(ValueError):
        cw.evaluated(rows, dict(pred, other="X"), rule)
    with pytest.raises(ValueError):
        cw.evaluated(rows, pred, dict(rule, excluded={}))
    with pytest.raises(ValueError):
        cw.evaluated(rows, pred, dict(rule, edges={"quiet": {"left": True}}))
    with pytest.raises(ValueError):
        cw.evaluated(rows, pred, dict(rule, references="bad"))


def test_controlled_cohort():
    clip = SimpleNamespace(id="a", text="R", tags=("added-noise",), wpm=20, snr=4, jitter=0)
    assert cw.excluded(clip.text, clip.tags) is None
    assert cw.excluded(clip.text, clip.tags, withheld=True) == "withheld"
    assert cw.excluded("  ") == "empty"
    assert cw.excluded("E", ["static"]) == "non-cw"
