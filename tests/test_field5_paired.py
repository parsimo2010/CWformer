import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "field5"))
from compare_development import paired


def test_paired_minute_bootstrap():
    # One occupied minute per session. A session cannot disappear from the bootstrap.
    result = paired([[np.array([20, 1, 4, 2])], [np.array([5, 2, 1, 0])]])
    assert result["edits"] == [5, 2] and result["characters"] == 25
    assert result["changes"] == [dict(change_pp=-12, lo=-12, hi=-12)]
    result = paired([[np.array([10, 1, 0, 1]), np.array([10, 1, 3, 2])], []])
    assert result["occupied_minutes"] == [2, 0]
    assert result["changes"] == [dict(change_pp=0, lo=-10, hi=10)]
    with pytest.raises(ValueError):
        paired([])
    with pytest.raises(ValueError):
        paired([[np.array([0, 2, 0, 1])]])
