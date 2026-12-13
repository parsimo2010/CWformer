from types import SimpleNamespace

from benchmarks.field5.stress_change import report
from neural_decoder.development_audit import edit_counts


def test_edits_reconcile_within_parent_before_aggregation():
    p = SimpleNamespace(id="p", capture="same", wpm=20, frames=24000, rate=8000)
    q = SimpleNamespace(id="q", capture="same", wpm=21, frames=24001, rate=8000)
    clean = edit_counts("BE K", "BE K")
    space = edit_counts("BE K", "BEK")
    both = edit_counts("BE K", "SEK")
    stats = report(
        [
            (p, "noise", clean, space),
            (p, "rival", space, clean),
            (q, "noise", clean, both),
        ]
    )
    strata = stats["strata"]
    assert strata["all"]["saved"] == 1 and strata["all"]["added"] == 3
    assert strata["<=20 WPM"]["a"] == strata["<=20 WPM"]["b"] == 1
    assert strata["20-35 WPM"]["b"] == strata["real time >3s"]["b"] == 2
    assert strata["all"]["letter_sub"] == strata["all"]["space_del"] == 1
    assert stats["cluster"]["passage"]["tie"] == 1
    assert stats["cluster"]["source"]["groups"] == 1
    assert stats["cluster"]["source"]["sum"] == 2
