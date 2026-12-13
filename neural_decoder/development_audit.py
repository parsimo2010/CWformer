"""Compare greedy edit patterns on identical, already registered development crops."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from neural_decoder import verified_cw as cw
from neural_decoder.field5_data import ROOT, read
from neural_decoder.field_eval import tags
from neural_decoder.select_field5 import identity, old_cohorts, tail_cohorts
from neural_decoder.train_field import distance, normalize


def edit_counts(a, b):
    """Unit-cost display alignment, preferring matches, then substitutions on ties."""
    result = Counter(characters=len(a), clips=1, spaces=a.count(" "), exact=int(a == b))
    if a == b:
        return result
    # Count pure space mistakes without relying on a particular alignment.
    if a.replace(" ", "") == b.replace(" ", ""):
        result["space_only_clips"] = 1
        result["space_only_edits"] = distance(a, b)
    chart = [list(range(len(b) + 1))]
    for i, left in enumerate(a, 1):
        row = [i]
        for j, right in enumerate(b, 1):
            row.append(min(chart[-1][j] + 1, row[j - 1] + 1, chart[-1][j - 1] + (left != right)))
        chart.append(row)
    i, j = len(a), len(b)
    result["edits"] = chart[i][j]
    while i or j:
        if i and j and chart[i][j] == chart[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            i -= 1
            j -= 1
            if a[i] == b[j]:
                continue
            name = "sub"
            left, right = a[i], b[j]
        elif i and chart[i][j] == chart[i - 1][j] + 1:
            i -= 1
            name = "del"
            left, right = a[i], None
        else:
            j -= 1
            name = "ins"
            left, right = None, b[j]
        space = " " in (left, right)
        result["space_" + name if space else "letter_" + name] += 1
        if not space:
            if i == 0:
                result["first"] += 1
            elif i >= len(a) - 1:
                result["last"] += 1
    return result


def ranges(row):
    yield "all"
    if isinstance(row, dict):
        return
    yield from tags(row)
    if row.wpm is not None:
        if row.wpm <= 10:
            yield "at most 10 WPM"
        elif row.wpm > 50:
            yield "over 50 WPM"
    if row.snr is not None and row.snr <= 0:
        yield "at most 0 dB"
    if row.jitter is not None and row.jitter > 10 and row.snr is not None and row.snr <= 5:
        yield "weak and irregular"
    if row.frames <= row.rate * 2:
        yield "short"


def audit(folder, sets, rules=None):
    summary = read(folder / ("verified.json" if rules is not None else "summary.json"))
    if summary["sha256"] != folder.name:
        raise ValueError("Changed development summary")
    result = {}
    for name, items in sets.items():
        if name not in summary["predictions"]:
            continue
        d = read(folder / summary["predictions"][name])
        if d["checkpoint"] != folder.name or d["features"] != identity(name, *items):
            raise ValueError("Wrong model or cached features")
        predictions = d["predictions"]
        rows = items[1]
        if rules is not None:
            rows, predictions, counts, waivers = cw.evaluated(rows, predictions, rules[name])
            if summary["changes"][name] != dict(counts=counts, waivers=waivers):
                raise ValueError("Changed verified-CW overrides")
        groups = defaultdict(Counter)
        for r in rows:
            uid, text = (r["id"], r["text"]) if isinstance(r, dict) else (r.id, r.text)
            edits = edit_counts(normalize(text), normalize(predictions[uid]))
            for k in ranges(r):
                groups[k].update(edits)
        if len(predictions) != groups["all"]["clips"] or any(
            groups["all"][k] != summary["development"][name][k] for k in ("characters", "edits")
        ):
            raise ValueError("Score differs from registered development scoring")
        result[name] = groups
    return dict(path=summary["path"], sha256=folder.name, breakdown=result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", help="Exact checkpoint suffix, e.g. base/ema-1500.pt")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--verified", action="store_true", help="Use the locked CW-only amendment")
    args = p.parse_args()
    rules = cw.rules() if args.verified else None
    sets = old_cohorts() | tail_cohorts(ROOT / "hdsdr")
    paths = {read(t)["path"]: t.parent for t in (ROOT / "development").glob("*/summary.json")}
    result = []
    for name in args.models:
        matches = [f for k, f in paths.items() if k.endswith("/" + name)]
        if len(matches) != 1:
            raise ValueError("Ambiguous or absent checkpoint " + name)
        row = audit(matches[0], sets, rules)
        result.append(row)
        print(name)
        for key, g in row["breakdown"].items():
            c = g["all"]
            print(
                key,
                c["edits"],
                c["characters"],
                c["space_only_edits"],
                c["space_ins"],
                c["space_del"],
                c["letter_sub"],
                c["letter_ins"],
                c["letter_del"],
            )
    args.out.write_bytes((json.dumps(result, indent=2, sort_keys=True) + "\n").encode())


if __name__ == "__main__":
    main()
