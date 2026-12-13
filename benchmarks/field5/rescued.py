"""After the receiver freeze, replay the additional historical 20 m passages."""

import argparse
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from neural_decoder.development_audit import edit_counts, ranges
from neural_decoder.field5_data import ROOT, read, records, sources
from neural_decoder.field_data import read_clip
from neural_decoder.greedy_receiver import acoustic_model, receive
from neural_decoder.rf_pairs import sha256
from neural_decoder.train_field import distance, normalize

CAPTURE = "0cc40ca0a4a88ccf34d5f911716a1a0beff5641cdb80dcb926a60f083dc05c73"
CATALOG = "7ec6788cb08b3137f03cf0895e9ffaf0b5ad1b6f6082000ca67478ba585f1f45"
RELEASED = "a288eeadf4aaed74e9969eb0107af83085a79d4b897f14328e63329cee7ca023"


def passages(folder):
    if sha256(folder / "catalog.jsonl.gz") != CATALOG:
        raise ValueError("The original extra 20 m set has changed")
    items = [c for c, _ in records(folder, sources()) if c.split == "test"]
    if not (
        len(items) == len({c.id for c in items}) == 592
        and sum(c.frames for c in items) == 12062286
        and sum(len(normalize(c.text)) for c in items) == 2186
        and all(c.capture == CAPTURE and c.rate == 8000 for c in items)
    ):
        raise ValueError("Unexpected test denominator")
    return items


def stream(model, audio):
    position = 0

    def pull(n):
        nonlocal position
        chunk = audio[position : position + n]
        position += len(chunk)
        return chunk

    sink = io.StringIO()
    replay = receive(model, pull, 8000, sink)
    if replay.frames != position or position != len(audio):
        raise ValueError("Partial replay")
    return normalize(sink.getvalue())


def compare(folder, final, prior):
    checkpoint = final / "cwformer-field-greedy.pt"
    lock = final / "frozen/training-lock.json"
    frozen = read(lock)
    if (
        sha256(prior) != RELEASED
        or sha256(checkpoint) != frozen["checkpoint"]
        or frozen["winner"] != read(final.parent / "selection.json")["neural"]["sha256"]
    ):
        raise ValueError("Require the same released and frozen acoustic weights")
    references = passages(folder)
    measurements = []
    counts = defaultdict(lambda: defaultdict(Counter))
    networks = dict(v4=acoustic_model(prior), field5=acoustic_model(checkpoint))
    for i, c in enumerate(references, 1):
        pcm = read_clip(folder, c)
        truth = normalize(c.text)
        groups = sorted(set(ranges(c)))
        row = dict(id=c.id, pcm=c.sha, reference=truth, groups=groups)
        for name, net in networks.items():
            copy = stream(net, pcm)
            v = edit_counts(truth, copy)
            v.update(
                nonspace_characters=len(truth.replace(" ", "")),
                nonspace_edits=distance(truth.replace(" ", ""), copy.replace(" ", "")),
            )
            row[name] = dict(text=copy, edits=v["edits"])
            for key in groups:
                counts[key][name].update(v)
        measurements.append(row)
        if i % 50 == 0:
            print(i, len(references), flush=True)
    for row in measurements:
        diff = row["field5"]["edits"] - row["v4"]["edits"]
        for key in row["groups"]:
            counts[key]["paired"]["more" if diff > 0 else "fewer" if diff < 0 else "tied"] += 1
    return dict(
        capture=CAPTURE,
        catalog=CATALOG,
        registered=sha256(HERE / "rescued.md"),
        script=sha256(Path(__file__)),
        training_lock=sha256(lock),
        v4=RELEASED,
        field5=sha256(checkpoint),
        groups=counts,
        clips=measurements,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical", type=Path, default=ROOT / "historical")
    parser.add_argument("--root", type=Path, default=ROOT / "final")
    parser.add_argument(
        "--prior", type=Path, default=Path("runs/greedy-risk/final/cwformer-field-greedy.pt")
    )
    args = parser.parse_args()
    payload = compare(args.historical, args.root, args.prior)
    (args.root / "rescued.json").write_bytes(
        (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()
    )
    print(payload["groups"]["all"])
