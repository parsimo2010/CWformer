"""Export capture provenance and reconstruct the published 20 m case/timing manifest."""

import argparse
import gzip
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from neural_decoder.field_data import catalog, read_clip
from neural_decoder.field_eval import tags
from neural_decoder.field_replay import symbols
from neural_decoder.select_field import digest


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(data, ensure_ascii=True, separators=(",", ":")) + "\n").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=Path("data/morsedecode-cw/corpus.json"))
    parser.add_argument("--challenge", type=Path, default=Path("runs/v3-challenge-valid/cases.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    args = parser.parse_args()
    clips, meta = catalog(args.catalog)
    raw = json.loads(args.catalog.read_bytes())
    parents = defaultdict(set)
    for rec in raw["recordings"]:
        ch = rec.get("channel", {})
        parents[ch.get("capture_sha256", rec["sha256"])].add(ch.get("capture_file", rec["file"]))
    dev = json.loads(args.challenge.read_bytes())
    by_id = {c.id: c for c in clips}
    groups = defaultdict(Counter)
    for c in clips:
        groups[(c.split, c.capture)]["clips"] += 1
    if dev["split"] != "valid" or dev["catalog"] != meta["sha256"]:
        raise ValueError("Development challenge manifest mismatch")
    for case in dev["cases"]:
        for role in ("parent", "rival"):
            if case[role]:
                c = by_id[case[role]]
                if c.split != "valid":
                    raise ValueError("Unexpected challenge origin")
                groups[(c.split, c.capture)][role + "_uses_in_stress_selection"] += 1
    audit = [
        dict(split=s, sha256=h, captures=sorted(parents[h]), **counts)
        for (s, h), counts in sorted(groups.items())
    ]
    noise = {p.as_posix(): digest(p) for p in sorted(Path("recordings").glob("noise_*.wav"))}
    sources = json.loads(Path(__file__).with_name("sources.json").read_bytes())
    known = (
        set(parents)
        | {r["sha256"] for r in raw["recordings"]}
        | {c.sha for c in clips}
        | set(noise.values())
    )
    if any(r["sha256"] in known for r in sources):
        raise ValueError("An archival source was previously used")
    write(
        args.provenance,
        {
            "catalog": meta,
            "captures": audit,
            "training_noise": noise,
            "challenge": digest(args.challenge),
            "archives": sources,
        },
    )
    decisions = args.catalog.parent / "review/dec06-20m/decisions.jsonl.gz"
    with gzip.open(decisions, "rt", encoding="utf8") as stream:
        review = {d["clip_id"]: d for d in map(json.loads, stream) if d["status"] == "scored"}
    rows, files = [], []
    for c in clips:
        if c.split != "test":
            continue
        cut = review[c.id]
        if (cut["pcm_sha256"], cut["text"], cut["capture_sha256"]) != (c.sha, c.text, c.capture):
            raise ValueError(f"Catalog/independent review mismatch: {c.id}")
        read_clip(args.catalog.parent, c)
        name = "audio/" + c.id + ".wav"
        files.append({"path": name, "sha256": digest(args.catalog.parent / name)})
        keys = symbols(c.text)
        marks = [{"symbol": s, "end": edges[-1][1]} for s, edges in zip(keys, cut["edges"], strict=True)]
        if any(not (0 <= m["end"] <= c.frames / c.rate + 0.001) for m in marks):
            raise ValueError(f"Endpoint outside labeled waveform: {c.id}")
        rows.append(
            {
                "id": c.id,
                "source": c.capture,
                "path": name,
                "start": 0,
                "end": None,
                "text": c.text,
                "characters": marks,
                "tags": list(tags(c)),
            }
        )
    write(
        args.out,
        {
            "corpus": "published-20m",
            "catalog": meta["sha256"],
            "review": digest(decisions),
            "files": files,
            "cases": rows,
        },
    )
    print(
        len(rows),
        sum(len(r["characters"]) for r in rows),
        hashlib.sha256(args.out.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    main()
