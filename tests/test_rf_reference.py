import importlib.util
from pathlib import Path


def test_consecutive_foreground_groups_keep_measured_word_and_reject_an_extra_mark():
    path = (
        Path(__file__).resolve().parents[1]
        / "benchmarks/local-carriers/rf_reference.py"
    )
    spec = importlib.util.spec_from_file_location("rf_reference", path)
    rf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rf)
    a = {
        "spans": [
            {
                "letters": [
                    {
                        "end": 1.01915,
                        "confirmed": True,
                        "word_end_confirmed": True,
                        "word_end": True,
                    },
                    {"end": 1.42317, "confirmed": True},
                ]
            }
        ]
    }
    b = {
        "spans": [
            {
                "role": "primary",
                "characters": [
                    {"text": "E", "end": 1.020, "confirmed": True},
                    {"text": " ", "confirmed": True},
                    {"text": "T", "end": 1.424, "confirmed": True},
                ],
            }
        ]
    }
    evidence = rf.adjacent_words(a, b)
    keys = [
        dict(start=0.97, end=1.020, a_end=1.01915, b_end=1.020, pitch=700),
        dict(start=1.300, end=1.424, a_end=1.42317, b_end=1.424, pitch=701),
    ]
    rows = [
        dict(
            id=s,
            text=s,
            characters=[k],
            start=k["start"] - 0.05,
            end=k["end"] + 0.05,
            tags=[],
            handoffs=[],
        )
        for s, k in zip("ET", keys)
    ]
    for hz, expected in ((925, ["E T"]), (702, ["E", "T"])):
        copies, _ = rf.continuous_passages(
            rows, [dict(start=1.12, end=1.17, pitch=hz)], evidence
        )
        assert [r["text"] for r in copies] == expected
