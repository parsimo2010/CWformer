"""Give independently verified training intervals precedence over acoustic pseudo-labels."""

import argparse
import json
import re
from pathlib import Path

from neural_decoder.field_data import encode_reference
from neural_decoder.rf_pairs import sha256
from neural_decoder.session_training import training_survey
from neural_decoder.source_marks import unique_source_marks


def split_review(row, rate=8000):
    keys = row["characters"]
    units = re.findall(r"<[A-Z]+>|.", row["text"])
    positions = [i for i, tok in enumerate(units) if tok != " "]
    if [units[i] for i in positions] != [k["symbol"] for k in keys]:
        raise ValueError("Literal training copy differs from timed symbols")
    i = 0
    while i < len(keys):
        j = i + 1
        while j < len(keys) and keys[j]["end"] - keys[i]["start"] < 7.5:
            j += 1
        if j < len(keys):
            # Prefer a supported word boundary once there is enough training context.
            stops = [
                n
                for n in range(i + 1, j + 1)
                if keys[n - 1]["end"] - keys[i]["start"] > 3
                and positions[n] - positions[n - 1] > 1
            ]
            if stops:
                j = stops[-1]
        start = row["start"] if i == 0 else (keys[i - 1]["end"] + keys[i]["start"]) / 2
        stop = (
            row["end"]
            if j == len(keys)
            else (keys[j - 1]["end"] + keys[j]["start"]) / 2
        )
        text = "".join(units[positions[i] : positions[j - 1] + 1])
        encode_reference(text, extended=True)
        if stop > start:
            yield {
                "start": round(start * rate),
                "stop": round(stop * rate),
                "text": text,
                "clean_ok": all(abs(k["pitch"] - 700) < 50 for k in keys[i:j]),
            }
        i = j


def merge(folder, pseudo_path, reference_paths):
    s = training_survey(folder)
    pseudo = json.loads(pseudo_path.read_bytes())
    cases, windows = [], {}
    survey_hash = sha256(folder / "survey.json")
    for path in reference_paths:
        gold = json.loads(path.read_bytes())
        if (
            gold["survey_sha256"] != survey_hash
            or gold["survey_sha256"] != pseudo["survey_sha256"]
            or gold["source_bounds"] != s["source_bounds"]
            or not gold["corpus"].endswith("-train")
            or set(windows).intersection(gold["reviewed_windows"])
        ):
            raise ValueError(
                "Review inputs must cover disjoint channels in the same training partition"
            )
        cases.extend(gold["cases"])
        windows.update(gold["reviewed_windows"])
    cases, duplicates = unique_source_marks(cases, windows, s["sample_rate"])
    intervals = {}
    reviewed, quiet = [], []
    for r in cases:
        channel = r["window"]
        ch = s["channels"][channel]
        if (
            ch["source"] != r["source"]
            or ch["path"] != r["path"]
            or ch["sha256"] != windows[channel]["sha256"]
        ):
            raise ValueError("Unverified training parent")
        intervals.setdefault(channel, []).append(
            (round(8000 * r["start"]), round(8000 * r["end"]))
        )
        if not r["characters"]:
            quiet.append(
                {
                    "channel": channel,
                    "label_type": "independent negative",
                    "start": round(r["start"] * 8000),
                    "stop": round(r["end"] * 8000),
                }
            )
        for example in split_review(r):
            example.update(
                channel=channel,
                label_type="independent literal",
                reference_case=r["id"],
                source_start_frame=ch["start_frame"] + 6 * example["start"],
                source_end_frame=min(
                    ch["end_frame"], ch["start_frame"] + 6 * example["stop"]
                ),
            )
            reviewed.append(example)

    def clear(x):
        return not any(
            b > x["start"] and a < x["stop"] for a, b in intervals.get(x["channel"], [])
        )

    rest = [
        dict(x, label_type="two-view acoustic pseudo-label")
        for x in pseudo["examples"]
        if clear(x)
    ]
    beds = [r for r in pseudo["receiver_beds"] if clear(r)] + quiet
    if not reviewed:
        raise ValueError("No independently reviewed keyed training text")
    return {
        **pseudo,
        "examples": reviewed + rest,
        "receiver_beds": beds,
        "review_sha256": [sha256(path) for path in reference_paths],
        "pseudo_sha256": sha256(pseudo_path),
        "label_type": "per-example",
        "counts": {
            "reviewed": len(reviewed),
            "pseudo": len(rest),
            "replaced_pseudo": len(pseudo["examples"]) - len(rest),
            "reviewed_quiet": len(quiet),
            "cross_bundle_duplicate_marks": len(duplicates),
        },
        "cross_bundle_duplicate_marks": duplicates,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--reference", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    value = merge(args.train, args.train / "training.json", args.reference)
    args.out.write_bytes((json.dumps(value, separators=(",", ":")) + "\n").encode())
    print(value["counts"], flush=True)


if __name__ == "__main__":
    main()
