import pytest

from neural_decoder.select_field5 import STRESS, key, objective, summarize


def test_aggregate_separates_prior_tail_and_challenge_scores():
    d = {
        k: dict(cer=0.1)
        for k in (
            "natural",
            "stress",
            "rf",
            "new-20m",
            "new-40m",
            "club",
            "conversation-1",
            "conversation-2",
            "dec5",
        )
    }
    d["dec5"]["cer"] = 0.95
    d["stress"]["conditions"] = {k: dict(cer=x) for k, x in zip(STRESS, [0.15, 0.10, 0.20])}
    d["minus36"] = dict(cer=0.4)
    assert "objective" not in objective(d)
    d.update(tail20=dict(cer=0.05), tail40=dict(cer=0.15))
    result = objective(d)
    assert result["continuous_objective"] == pytest.approx(0.1)
    assert result["objective"] == pytest.approx(0.6 * 0.1 + 0.25 * 0.1 + 0.1 * 0.15 + 0.05 * 0.4)


def test_score_counts_errors_in_quiet_and_display_expansion():
    cases = [dict(id="quiet", text=""), dict(id="traffic", text="R <BT>")]
    result = summarize("club", (None, cases, "folder"), {"quiet": "E", "traffic": "R ="})
    assert result["characters"] == 6 and result["edits"] == 1
    with pytest.raises(ValueError):
        summarize("club", (None, cases, "folder"), {"traffic": "R ="})


def test_finalist_priority():
    row = dict(
        objective=0.11,
        development={"natural": {"cer": 0.03}},
        params=100,
        incumbent=True,
        step=3500,
    )
    assert key(row) < key(dict(row, incumbent=False, step=1500))
    assert key(row) > key(dict(row, params=99, incumbent=False))
    assert key(row) < key(dict(row, objective=0.111, params=99))
