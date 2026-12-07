"""Compare independently measured sender gaps with frozen transcript word divisions."""

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def joins(case):
    """Read the ordinary space before each keyed symbol, preserving prosigns."""
    text = case["text"]
    cursor = 0
    for i, key in enumerate(case["characters"]):
        has_space = text.startswith(" ", cursor)
        cursor += int(has_space)
        if not text.startswith(key["symbol"], cursor):
            raise ValueError(f"Literal copy differs from timed symbols in {case['id']}")
        cursor += len(key["symbol"])
        if i:
            yield i, has_space
    if cursor != len(text):
        raise ValueError(f"Unparsed transcript tail in {case['id']}")


def minimum_edits(case, hyp, ambiguous):
    """Minimum display edits when a measured ambiguous join permits either spacing."""
    divisions = dict(joins(case))
    row = list(range(len(hyp) + 1))

    def advance(prior, char):
        next_row = [prior[0] + 1]
        for j, predicted in enumerate(hyp, 1):
            next_row.append(
                min(next_row[-1] + 1, prior[j] + 1, prior[j - 1] + (char != predicted))
            )
        return next_row

    for i, key in enumerate(case["characters"]):
        if i in ambiguous:
            spaced = advance(row, " ")
            row = [min(a, b) for a, b in zip(row, spaced, strict=True)]
        elif divisions.get(i):
            row = advance(row, " ")
        for char in key["symbol"]:
            row = advance(row, char)
    return row[-1]


def sensitivity(ref, gap_audit, outputs):
    uncertain = defaultdict(set)
    for g in gap_audit["joins"]:
        if g["outcome"] == "ambiguous":
            uncertain[g["case"]].add(g["index"])
    if {r["id"] for r in ref["cases"]} != set(outputs):
        raise ValueError("Replay outputs must cover every frozen reference case")
    fixed = flexible = characters = altered = 0
    for case in ref["cases"]:
        pred = outputs[case["id"]]
        errors = minimum_edits(case, pred, ())
        lower = minimum_edits(case, pred, uncertain[case["id"]])
        fixed += errors
        flexible += lower
        characters += len(case["text"])
        altered += lower != errors
    return dict(
        official_edits=fixed,
        official_characters=characters,
        minimum_edits_with_ambiguous_spacing=flexible,
        cases_with_lower_edited_distance=altered,
        ambiguous_joins=sum(map(len, uncertain.values())),
    )


def audit(ref, observations):
    rows = []
    for case in ref["cases"]:
        win = case["window"]
        offset = ref["reviewed_windows"][win]["start"]
        for i, space in joins(case):
            left, right = case["characters"][i - 1 : i + 1]
            stop = left["end"] - offset
            start = right["start"] - offset
            if i in case["handoffs"] or abs(left["pitch"] - right["pitch"]) > 60:
                outcome = "carrier or sender change"
            else:
                matches = [
                    gap
                    for gap in observations[win]
                    if abs(gap["previous_end"] - stop) <= 0.035
                    and abs(gap["next_start"] - start) <= 0.035
                    and abs(gap["pitch_hz"] - left["pitch"]) <= 45
                    and abs(gap["pitch_hz"] - right["pitch"]) <= 45
                ]
                strong = {g["decision"] for g in matches if g["strong"]}
                if len(strong) == 1:
                    decision = strong.pop()
                    if decision not in ("letter", "word"):
                        raise ValueError(
                            "A strong observation needs a letter/word decision"
                        )
                    outcome = (
                        "confirmed" if (decision == "word") == space else "contradicted"
                    )
                else:
                    outcome = "ambiguous" if matches else "unmatched"
            rows.append(
                dict(case=case["id"], index=i, window=win, word=space, outcome=outcome)
            )
    counts = Counter(r["outcome"] for r in rows)
    return dict(
        verified_passage_joins=len(rows),
        word_boundaries=sum(r["word"] for r in rows),
        outcomes=dict(counts),
        per_window={
            win: dict(Counter(r["outcome"] for r in rows if r["window"] == win))
            for win in sorted(ref["reviewed_windows"])
        },
        joins=rows,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=("development", "confirmation"), required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    path = HERE / (args.split + ".json")
    bundle = HERE / (args.split + "-spacing-reads.json.gz")
    ref = json.loads(path.read_bytes())
    payload = gzip.decompress(bundle.read_bytes())
    extra = json.loads(payload)
    if args.split == "development":
        gaps = defaultdict(list)
        audio_hashes = {
            name: q["input_wav_sha256"] for name, q in extra["source_audio"].items()
        }
        for g in extra["boundaries"]:
            if g["role"] == "primary":
                gaps[g["file"]].append(
                    dict(
                        previous_end=g["left_key_up_s"],
                        next_start=g["right_key_down_s"],
                        pitch_hz=g["carrier_hz"],
                        decision=g["strong_class"] or "ambiguous",
                        strong=bool(g["strong_class"]),
                    )
                )
    else:
        audio_hashes = {name: q["wave_sha256"] for name, q in extra["coverage"].items()}
        gaps = {
            win: [g for g in values if g["role"] == "primary"]
            for win, values in extra["windows"].items()
        }
    if audio_hashes != {k: w["sha256"] for k, w in ref["reviewed_windows"].items()}:
        raise ValueError("Gap observations and frozen transcript used different PCM")
    if set(gaps) != set(ref["reviewed_windows"]):
        raise ValueError("Independent gap audit must cover every registered window")
    report = audit(ref, gaps)
    report["manifest_sha256"] = file_hash(path)
    report["read_sha256"] = hashlib.sha256(payload).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(report, separators=(",", ":")) + "\n").encode())
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in ("joins", "per_window")}
        )
    )


if __name__ == "__main__":
    main()
