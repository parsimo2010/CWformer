"""Characterize acoustic, letter-grouping and word-gap errors on registered development audio."""

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from neural_decoder.field_replay import symbols
from neural_decoder.latency_eval import edit_alignment
from neural_decoder.sender_timing import CODES
from neural_decoder.train_field import distance, normalize


def read(path):
    return json.loads(path.read_bytes())


def characterize(cases, predictions):
    counts = Counter()
    substitutions = Counter()
    for row in cases:
        ref = normalize(row["text"])
        hyp = normalize(predictions[row["id"]])
        edits = distance(ref, hyp)
        counts.update(cases=1, characters=len(ref), edits=edits)
        if not edits:
            continue
        keys, out = symbols(ref), symbols(hyp)
        alignment = edit_alignment(keys, out)
        if keys == out:
            counts["word_spacing_only_edits"] += edits
        elif not out:
            counts["empty_output_edits"] += edits
        elif not keys:
            counts["quiet_insertions"] += edits
        elif all(c.strip("<>") in CODES for c in keys + out):
            intended = "".join(CODES[c.strip("<>")] for c in keys)
            observed = "".join(CODES[c.strip("<>")] for c in out)
            if intended == observed:
                counts["letter_grouping_only_edits"] += edits
            else:
                counts["different_marks_edits"] += edits
                counts["different_marks_count"] += distance(intended, observed)
        else:
            counts["unsupported_spelling_edits"] += edits
        if len(keys) <= 3:
            counts["edits_on_three_or_fewer_keyed_characters"] += edits
        paired = [p for p, (i, j) in enumerate(alignment) if i is not None and j is not None]
        for p, (i, j) in enumerate(alignment):
            edge = "outside_paired_span" if not paired or not paired[0] <= p <= paired[-1] else "inside_paired_span"
            if i is None:
                counts["keyed_insertions_" + edge] += 1
            elif j is None:
                counts["keyed_deletions_" + edge] += 1
            elif keys[i] != out[j]:
                counts["keyed_substitutions"] += 1
                substitutions[keys[i] + " to " + out[j]] += 1
    return dict(counts=counts, substitutions=dict(substitutions.most_common()))


def main():
    previous = HERE.parent / "continuous-field/workstation/selection.json"
    candidate = read(previous)["neural"]
    loc = HERE.parent / "receiver-views"
    cohorts = {
        "new-20m": loc / "new-20m-valid.json",
        "new-40m": loc / "new-40m-valid.json",
        "club": Path("runs/receiver-views/contests/valid.json"),
        **{n: HERE.parent / "continuous-field/development.json" for n in candidate["development"]
           if n.startswith("conversation-")},
    }
    result = {}
    for name, manifest in cohorts.items():
        metrics = candidate["development"][name]
        predictions = read(Path("runs/receiver-views/development-scores") / metrics["cache"])["predictions"]
        cases = [r for r in read(manifest)["cases"] if r["id"] in predictions]
        if len(cases) != len(predictions):
            raise ValueError("Missing a development reference")
        report = characterize(cases, predictions)
        if any(report["counts"][k] != metrics[k] for k in ("edits", "characters")):
            raise ValueError("Diagnostic differs from registered development score")
        result[name] = report
    target = HERE / "development-errors.json"
    target.write_bytes((json.dumps(dict(checkpoint=candidate["sha256"], cohorts=result), indent=2) + "\n").encode())
    for name, report in result.items():
        print(name, report["counts"])


if __name__ == "__main__":
    main()
