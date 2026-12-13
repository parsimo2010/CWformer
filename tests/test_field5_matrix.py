"""The extreme-speed sweep stays separate from development and pairs levels strictly."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

BASE = Path(__file__).resolve().parents[1] / "benchmarks" / "field5"
sys.path.insert(0, str(BASE))
import keying_matrix as matrix


def test_matrix_is_frozen_and_balanced():
    data = json.loads((BASE / "matrix.json").read_bytes())
    assert data["count"] == len(data["cases"]) == 480
    assert (
        data["code"]
        == matrix.code(data["cases"])
        == "10fbd9b91715287d2f422a35a135ffc251b3d4ec7444e0d81242fd4395efeff7"
    )
    assert len({r["pcm"] for r in data["cases"]}) == 480
    assert sum(len(r["text"]) for r in data["cases"]) == 17220
    by_id = {(r["wpm"], r["style"], r["rep"], r["snr"]): r for r in data["cases"]}
    for wpm in matrix.SPEED:
        for rep in range(3):
            text = by_id[wpm, "clock", rep, -8]["text"]
            for style in matrix.STYLE:
                marks, expected = matrix.sequence(wpm, style, rep)
                assert expected == text
                assert ["".join(note for _, _, note in group) for group in marks] == [
                    matrix.MORSE_TABLE[c] for c in expected if c != " "
                ]
                for level in matrix.LEVEL:
                    row = by_id[wpm, style, rep, level]
                    assert row["marks"] == marks and row["text"] == expected


@pytest.mark.parametrize("speed,style", [(3, "clock"), (80, "erratic")])
def test_physical_level_and_cut(speed, style):
    # Decompose the peak-normalized integer mixture using only off-mark silence.
    rows = list(matrix.signals(speed, style, 0))
    cold, a = rows[0]
    hot, b = rows[-1]
    assert np.max(np.abs(a)) == np.max(np.abs(b)) == 28500
    assert len(a) == len(b) == cold["frames"]
    ratio = np.std(a[:4000]) / np.std(b[:4000])
    delta = 10 ** ((hot["snr"] - cold["snr"]) / 20)
    tone = (b * ratio - a) / (delta - 1)
    noise = a - tone
    n = len(a)
    spectrum = abs(np.fft.rfft(noise)) ** 2
    power = (
        2 * spectrum[abs(np.fft.rfftfreq(n, 1 / matrix.SR) - cold["pitch"]) <= 125].sum() / n**2
    )
    marks = [
        np.mean(tone[s + (e - s) // 4 : e - (e - s) // 4] ** 2)
        for group in cold["marks"]
        for s, e, _ in group
    ]
    assert 10 * np.log10(np.median(marks) / power) == pytest.approx(-8, abs=0.01)
    if style == "clock":
        for group in cold["marks"]:
            for s, e, mark in group:
                assert e - s == pytest.approx(
                    1.2 / speed * matrix.SR * (1 if mark == "." else 3), abs=1
                )
    assert all(r["frames"] == len(x) and x.dtype == "<i2" for r, x in rows)
