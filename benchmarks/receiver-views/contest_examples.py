"""Separate the two-reader club references by original event and build train-only crops."""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from neural_decoder.reviewed_training import split_review
from neural_decoder.rf_pairs import sha256


def write(path, obj):
    path.write_bytes((json.dumps(obj, separators=(",", ":")) + "\n").encode())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/receiver-views/contests"))
    p.add_argument("--reference", type=Path, required=True)
    args = p.parse_args()
    root = args.root
    locked = json.loads((HERE / "contest-sources.json").read_bytes())
    reference = json.loads(args.reference.read_bytes())
    windows = json.loads((root / "map.json").read_bytes())
    if (
        reference["corpus"] != "club-training-and-development"
        or reference["reviewed_windows"] != windows
    ):
        raise ValueError("Club adjudication differs from its anonymous audio map")
    for split in ("train", "valid"):
        sources = {r["id"]: r["sha256"] for r in locked if r["split"] == split}
        for name, digest in sources.items():
            if sha256(root / "originals" / (name + ".mp3")) != digest:
                raise ValueError(f"Changed original audio for {name}")
        cases = [r for r in reference["cases"] if r["source"] in sources]
        if {r["source"] for r in cases} != set(sources):
            raise ValueError("Each registered event requires acoustic coverage")
        files = [
            {"path": name + ".mp3", "sha256": digest}
            for name, digest in sources.items()
        ]
        write(
            root / (split + ".json"),
            {"sources": sources, "files": files, "cases": cases},
        )
        if split == "valid":
            continue
        examples = []
        hashes = {}
        for case in cases:
            name = case["window"]
            window = windows[name]
            if window["source"] != case["source"]:
                raise ValueError("Club training parent changed")
            origin = round(window["start"] * 8000)
            for crop in split_review(case):
                crop.update(
                    channel=name,
                    source=case["source"],
                    label_type="independent literal",
                    clean_ok=False,
                )
                crop["start"] -= origin
                crop["stop"] -= origin
                if (
                    not 0
                    <= crop["start"]
                    < crop["stop"]
                    <= round((window["end"] - window["start"]) * 8000)
                ):
                    raise ValueError("Club training crop exceeds original window")
                hashes[name] = window["sha256"]
                examples.append(crop)
        write(
            root / "training.json",
            {
                "format": "reviewed-contest-audio-v1",
                "sources": sources,
                "reference": sha256(args.reference),
                "windows": hashes,
                "examples": examples,
            },
        )
        print(
            len(examples),
            sum(len(r["text"]) for r in examples),
            "cross-station training crops / characters",
        )


if __name__ == "__main__":
    main()
