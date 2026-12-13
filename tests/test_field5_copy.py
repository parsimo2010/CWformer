"""The comparison must align physically before checking any proposed labels."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "field5"))
import copy_recall as audit


def make(start, code=".", *, gap=False, n=0, stream=0, group="x", pitch=700):
    return audit.Key("s", stream, start, start + 0.1, pitch, code, group, n, gap)


def test_duplicate_and_boundary_matching():
    a = make(0.998)
    b = make(1.8, "-", n=1, gap=True)
    other = make(1.802, "-", stream=1, n=1, gap=True)
    wrong = make(1.802, "-", n=1, gap=True, pitch=719)
    x = make(1.008, group="y")
    y = make(1.81, "-", group="y", n=1)
    before = [("20m", a, ["all"], None), ("20m", b, ["all"], a), ("20m", a, ["all"], None)]
    result = audit.score(before, [x, y, other, wrong])
    assert result["all"] == dict(
        keys=3, same_extent=3, same_code=3, gaps=1, same_both_codes=1, other_gap=1
    )
    assert result["unique"]["keys"] == 2
    # A closer disagreeing pulse must win over a slightly worse, matching pattern.
    result = audit.score(before, [x, y, other, wrong, make(1.801, "..", n=1)])
    assert result["all"]["other_code"] == 1
    assert not result["all"]["same_both_codes"]
    assert audit.score(before, [x, other, wrong])["all"]["same_extent"] == 2


def test_spacing_signs_and_speed():
    assert audit.spaces("3<BT> <AR> A", 4) == [False, False, True, True]
    with pytest.raises(ValueError):
        audit.spaces("3<AR>", 3)
    assert audit.timing([dict(code="--.", mark_ms=[90, 90, 30])]) == ["all", "few_marks"]
    assert audit.timing([dict(code="--..", mark_ms=[60, 60, 20, 20])]) == ["all", "gt40", "gt50"]
    assert audit.timing([dict(code="--..", mark_ms=[360, 1200, 120, 200])]) == [
        "all",
        "le10",
        "uneven",
    ]
    with pytest.raises(ValueError, match="Missing timing"):
        audit.timing([dict(code="--", mark_ms=[65])])
