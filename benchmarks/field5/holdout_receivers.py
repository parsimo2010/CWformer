"""Replay test-only comparisons through the locked native EOF rule, after the freeze."""

import argparse
from pathlib import Path

import receiver_compare as replay
import soundfile as sf

from neural_decoder.field_replay import native_end


def test_material():
    sets = replay.material("test")
    for path, rows, base in sets.values():
        info = {}
        for row in rows:
            if row["path"] not in info:
                info[row["path"]] = sf.info(base / row["path"])
            stop, over = native_end(row, info[row["path"]])
            if over:
                if row["id"] != "forty-138181" or over != 2:
                    raise ValueError("Unexpected EOF overhang in test recordings")
                row["end"] = stop
    return sets


def run(md):
    data = test_material()
    original = replay.material
    try:
        replay.material = lambda phase: data
        replay.replay("test", md, "morsedecode", [])
        replay.replay("test", md, "v4", ["rf-holdout"])
    finally:
        replay.material = original


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--md", type=Path, required=True)
    run(p.parse_args().md)
