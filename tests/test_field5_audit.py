import itertools

from neural_decoder.development_audit import edit_counts
from neural_decoder.train_field import distance


def test_only_spacing_is_an_alignment_free_counter():
    result = edit_counts("CQ CQ CQ", "CQCQ  CQ")
    assert result["space_only_edits"] == 2
    assert result["space_ins"] == result["space_del"] == 1
    assert not edit_counts("CQ CQ", "CQ C")["space_only_clips"]
    assert edit_counts("", "K")["letter_ins"] == 1
    assert edit_counts("CQ", "")["letter_del"] == 2


def test_edit_buckets_exhaust_display_distance():
    variants = [
        "".join(seq) for size in range(4) for seq in itertools.product(" ET", repeat=size)
    ]
    for a, b in itertools.product(variants, repeat=2):
        c = edit_counts(a, b)
        assert sum(
            c[p + "_" + k] for k in ("sub", "ins", "del") for p in ("letter", "space")
        ) == distance(a, b)
