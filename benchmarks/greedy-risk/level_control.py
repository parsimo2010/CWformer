"""Measure input-level sensitivity on fixed development waveforms at unchanged SNR."""

import argparse
import hashlib
import io
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from neural_decoder.field_data import catalog, read_clip
from neural_decoder.greedy_receiver import acoustic_model, receive_file
from neural_decoder.select_field import digest
from neural_decoder.train_field import distance, normalize


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument(
        "--catalog", type=Path, default=Path("data/morsedecode-cw/corpus.json")
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    lock = json.loads((HERE / "workstation/confirmation-lock.json").read_bytes())
    if digest(args.checkpoint) != lock["checkpoint"]:
        raise ValueError("Use the frozen receiver")
    clips, meta = catalog(args.catalog)
    sources = defaultdict(list)
    for c in clips:
        if c.split == "valid":
            sources[c.capture].append(c)
    model = acoustic_model(args.checkpoint)
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        wav = Path(folder) / "gain.wav"
        for group in sources.values():
            ordered = sorted(
                group,
                key=lambda c: hashlib.sha256(
                    ("cw-level-control|" + c.id).encode()
                ).digest(),
            )
            for c in ordered[:2]:
                original = read_clip(args.catalog.parent, c)
                expected = normalize(c.text)
                for db in (0, -18, -36, -54):
                    # Floating-point storage scales the signal and its original noise together.
                    sf.write(wav, original * (10 ** (db / 20)), c.rate, subtype="FLOAT")
                    text = io.StringIO()
                    receive_file(model, wav, text)
                    observed = normalize(text.getvalue())
                    rows.append(
                        dict(
                            capture=c.capture,
                            id=c.id,
                            gain_db=db,
                            expected=expected,
                            observed=observed,
                            edits=distance(expected, observed),
                            characters=len(expected),
                        )
                    )
    totals = {}
    for db in (0, -18, -36, -54):
        selected = [r for r in rows if r["gain_db"] == db]
        totals[db] = dict(
            cases=len(selected),
            edits=sum(r["edits"] for r in selected),
            characters=sum(r["characters"] for r in selected),
        )
    args.out.write_bytes(
        (
            json.dumps(
                dict(
                    checkpoint=lock["checkpoint"],
                    catalog=meta["sha256"],
                    sources=len(sources),
                    results=totals,
                    cases=rows,
                ),
                indent=2,
            )
            + "\n"
        ).encode()
    )
    print(json.dumps(totals))


if __name__ == "__main__":
    main()
