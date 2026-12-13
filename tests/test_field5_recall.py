"""Source-clock regression checks on the catalog-free RF coverage comparison."""

import gzip
import importlib.util
import json
from pathlib import Path

import pytest

FILE = Path(__file__).resolve().parents[1] / "benchmarks/field5/search_recall.py"
spec = importlib.util.spec_from_file_location("search_recall", FILE)
search = importlib.util.module_from_spec(spec)
spec.loader.exec_module(search)


def test_coverage_requires_complete_union_at_correct_pitch_and_ear():
    entries = [
        (1, 0, 60, -19, "primary"),
        (1, 60, 101, -37.1, "deep"),
        (0, 0, 100, -28, "primary"),
        (1, 60, 102, -38.1, "primary"),
        (0, 0, 30, -80, "primary"),
        (0, 31, 120, -80, "deep"),
    ]
    keys = [(1, 0, 100, -28), (0, 1, 101, -80)]
    counts = search.measure(keys, entries, ["primary", "deep"])
    assert counts == dict(
        keys=2, primary_10=0, deep_10=1, overlap_10=2, primary_18=1, deep_18=1, overlap_18=2
    )
    with pytest.raises(ValueError, match="Unknown"):
        search.measure(keys, entries, ["primary"])


def test_source_alignment_and_identical_stereo():
    events = {
        "q": dict(family="quadrature", rate=96000, sha256="ab"),
        "audio": dict(family="contest", streams=[0], identical_stereo=True),
        "rf": dict(rate=48000, sha256="cd"),
    }
    window = dict(
        source="q",
        original_sha256="ab",
        original_start_frame=192000,
        source_rate=96000,
        original_offset_hz=38000,
    )
    assert search.mapper(dict(source="q", window="w"), events, {"w": window}, {}) == (2, 37300, 0)
    assert search.mapper(dict(source="audio", channel=1), events, {}, {}) == (0, 0, 0)
    dec = {"xyz": dict(source="cd", rate=48000, frequency_offset_hz=-11000)}
    assert search.mapper(dict(source="rf", path="sender/xyz.wav"), events, {}, dec) == (
        0,
        -11700,
        0,
    )
    with pytest.raises(ValueError, match="source"):
        search.mapper(
            dict(source="q", window="w"), events, {"w": {**window, "original_sha256": "bb"}}, {}
        )


def test_survey_seal(tmp_path):
    survey = tmp_path / "primary-survey.jsonl.gz"
    file = dict(sha256="a", bounds=[0, 200], channels=[{"k": -21}], n=2, center=2000, stream=1)
    with gzip.open(survey, "wb") as f:
        f.write(json.dumps(file).encode() + b"\n")
    report = dict(survey=search.digest(survey), total=dict(channels=1))
    (tmp_path / "primary-coverage.json").write_bytes(json.dumps(report).encode())
    entry = search.search("primary", tmp_path, tmp_path)
    assert search.centers({"primary": entry}, {"a"})["a"] == [(1, 0, 200, 1989.5, "primary")]
    with pytest.raises(ValueError, match="size"):
        search.centers({"primary": (entry[0], entry[1], 2)}, set())
    survey.write_bytes(b"")
    with pytest.raises(ValueError, match="sealing"):
        search.search("primary", tmp_path, tmp_path)
