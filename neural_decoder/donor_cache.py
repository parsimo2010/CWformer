"""Mirror only authorized original training PCM for hybrid and character-splice donors."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path

from neural_decoder.survey_cache import Bank, build


class Donors:
    def __init__(self, root, clips):
        self.rows = [(root, c, None) for c in clips if c.split == "train"]
        if not self.rows or any(c.rate != 8000 for _, c, _ in self.rows):
            raise ValueError("Expected native 8 kHz training clips")
        self.ids = {c.id: i for i, (_, c, _) in enumerate(self.rows)}
        if len(self.ids) != len(self.rows):
            raise ValueError("Duplicate donor")
        self.identity = hashlib.sha256(
            "".join(c.sha for _, c, _ in self.rows).encode()
        ).hexdigest()
        self.by_source = Counter(c.capture for _, c, _ in self.rows)
        self.dropped = {}
        self.bank = None

    def load(self, directory):
        self.bank = Bank(directory, self.identity, [c for _, c, _ in self.rows])
        self.bank.preload()
        return self

    def read(self, clip):
        if clip.split != "train" or clip.id not in self.ids or self.bank is None:
            raise ValueError("Not a training donor")
        index = self.ids[clip.id]
        expected = self.rows[index][1]
        if (clip.sha, clip.rate, clip.frames) != (expected.sha, expected.rate, expected.frames):
            raise ValueError("Donor has changed")
        return self.bank.read(index, clip)


if __name__ == "__main__":
    from neural_decoder.field_data import catalog
    from neural_decoder.train_field5 import ORIGINAL

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--catalog", type=Path, default=Path("runs/field5/dec06/corpus.json"))
    args = parser.parse_args()
    clips, meta = catalog(args.catalog)
    if meta["sha256"] != ORIGINAL:
        raise ValueError("The original field catalog has changed")
    build(Donors(args.catalog.parent, clips), args.out)
