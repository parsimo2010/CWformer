"""Join two blind measurements of word timing to the verified training marks."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def digest(data):
    return hashlib.sha256(data).hexdigest()


def nearby(observations, left, right, origin):
    return [
        g
        for g in observations
        if g.get("role", "primary") == "primary"
        and abs(g["pitch_hz"] - left["pitch"]) <= 45
        and abs(g["pitch_hz"] - right["pitch"]) <= 45
        and abs(g["previous_end"] - (left["end"] - origin)) <= 0.035
        and abs(g["next_start"] - (right["start"] - origin)) <= 0.035
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--reads", nargs=2, type=Path, help="Two original blind training gap audits"
    )
    args = p.parse_args()
    source = HERE.parent / "continuous-field/train.json"
    data = json.loads(source.read_bytes())
    bundle = HERE / "training-spacing-reads.json.gz"
    if args.reads:
        raw = [json.loads(path.read_bytes()) for path in args.reads]
        bundle.write_bytes(
            gzip.compress(json.dumps(raw, separators=(",", ":")).encode(), mtime=0)
        )
    a, b = json.loads(gzip.decompress(bundle.read_bytes()))
    expected = {win: g["sha256"] for win, g in data["reviewed_windows"].items()}
    if expected != {
        k: v["wave_sha256"] for k, v in a["coverage"].items()
    } or expected != {k: v["sha256"] for k, v in b["source_audio"].items()}:
        raise ValueError(
            "Training reads do not cover exactly the original training PCM files"
        )
    if set(a["windows"]) != set(expected) or set(b["windows"]) != set(expected):
        raise ValueError("Training-only gap observations are incomplete")
    uncertain = []
    counts = Counter()
    for case in data["cases"]:
        win = case["window"]
        origin = data["reviewed_windows"][win]["start"]
        for i, (left, right) in enumerate(
            zip(case["characters"], case["characters"][1:]), 1
        ):
            if i in case["handoffs"] or abs(left["pitch"] - right["pitch"]) > 60:
                counts["switch"] += 1
                continue
            pair = [
                nearby(reader["windows"][win], left, right, origin) for reader in (a, b)
            ]
            if not all(pair):
                counts["unmatched"] += 1
                continue
            modes = [{g["decision"] for g in near if g["strong"]} for near in pair]
            if modes[0] == modes[1] and len(modes[0]) == 1:
                counts["strong_agreement"] += 1
                continue
            counts["uncertain"] += 1
            offset = round(8000 * origin)
            uncertain.append(
                [
                    win,
                    round(8000 * left["end"]) - offset,
                    round(8000 * right["end"]) - offset,
                ]
            )
    packed = dict(
        manifest=digest(source.read_bytes()),
        reads=digest(bundle.read_bytes()),
        counts=dict(counts),
        uncertain=sorted(uncertain),
    )
    (HERE / "training-gaps.json").write_bytes(
        (json.dumps(packed, separators=(",", ":")) + "\n").encode()
    )
    print(json.dumps(dict(counts)), flush=True)


if __name__ == "__main__":
    main()
