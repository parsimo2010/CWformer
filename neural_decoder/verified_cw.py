"""Display-edit scoring restricted to verified keying, with evidence at crop boundaries."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from neural_decoder.train_field import distance, normalize

TOKEN = re.compile(r"<[A-Z]+>|[^ ]")
RULE = Path("benchmarks/field5/scoring.md")
EVIDENCE = Path("benchmarks/field5/verified-edges.json")
NEGATIVE = {
    "unkeyed receiver",
    "unkeyed",
    "non-cw",
    "non cw",
    "uncertain",
    "untranscribed",
    "no cw",
    "no-cw",
    "static",
    "static only",
    "static-only",
    "noise only",
    "noise-only",
    "no signal",
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(rows):
    data = sorted((k, normalize(v)) for k, v in rows)
    return hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()


def excluded(text, tags=(), *, keys=None, withheld=False):
    if withheld:
        return "withheld"
    if not normalize(text):
        return "empty"
    if {str(tag).lower().strip() for tag in tags} & NEGATIVE:
        return "non-cw"
    if keys is not None and not keys:
        return "no verified marks"
    return None


def crossing(marks, cut, side, anchor):
    """An actual cut through one character with keyed energy in and out of the crop."""
    if side not in {"left", "right"} or not marks:
        raise ValueError("Invalid key evidence")
    if any(b <= a or i and a < marks[i - 1][1] for i, (a, b, *_) in enumerate(marks)):
        raise ValueError("Invalid character clock")
    if side == "left":
        separation = anchor - marks[-1][1]
    else:
        separation = marks[0][0] - anchor
    if separation + 1e-9 < 0.035:
        return False
    before = sum(max(0, min(b, cut) - a) for a, b, *_ in marks)
    after = sum(max(0, b - max(a, cut)) for a, b, *_ in marks)
    return min(before, after) + 1e-9 >= 0.014


def bounded(reference, hypothesis, edges=()):
    """Return normalized text after at most one proven *insertion* on either side."""
    a, b = normalize(reference), normalize(hypothesis)
    if not a or not b or not edges or a == b:
        return b, ()
    target = TOKEN.findall(a)
    tokens = list(TOKEN.finditer(b))
    options = []
    if len(tokens) >= 2:
        if "left" in edges and tokens[1].group() == target[0]:
            options.append((tokens[1].start(), len(b), ("left",)))
        if "right" in edges and tokens[-2].group() == target[-1]:
            options.append((0, tokens[-2].end(), ("right",)))
        if len(options) == 2 and len(tokens) >= 3:
            options.append((tokens[1].start(), tokens[-2].end(), ("left", "right")))
    if not options:
        return b, ()
    raw = distance(a, b)
    best = b
    used = ()
    for i, j, sides in options:
        part = b[i:j]
        saved = len(b) - len(part)
        if not part or saved > raw or len(part) >= len(best):
            continue
        # The innermost adjacent token(s) match complete reference symbols.
        # Equal boundary symbols can be peeled off any minimum-cost alignment.
        if len(sides) == 2 and len(target) > 1 and len(tokens) == 3:
            continue
        if raw == saved + distance(a, part):
            best, used = part, sides
    return best, used


def entries(rows):
    for r in rows:
        if isinstance(r, dict):
            yield r["id"], normalize(r["text"]), r.get("tags", ()), r.get("characters")
        else:
            yield r.id, normalize(r.text), r.tags, None


def locked(rows, rule):
    names = {k: v for k, v, _, _ in entries(rows)}
    if len(names) != len(rows) or identity(names.items()) != rule["references"]:
        raise ValueError("Reference inventory changed")
    if not set(rule["edges"]) <= names.keys() or not set(rule["excluded"]) <= names.keys():
        raise ValueError("Unknown exception")
    for k, t, tags, keys in entries(rows):
        reason = excluded(t, tags, keys=keys, withheld=rule["excluded"].get(k) == "withheld")
        if reason != rule["excluded"].get(k):
            raise ValueError("Eligibility changed")
        e = rule["edges"].get(k)
        if e is not None and (
            not e or reason or not e.keys() <= {"left", "right"} or any(not v for v in e.values())
        ):
            raise ValueError("Invalid boundary evidence")


def evaluated(rows, predictions, rule):
    locked(rows, rule)
    if set(predictions) != {s[0] for s in entries(rows)}:
        raise ValueError("Incomplete or extraneous predictions")
    keep = []
    guesses = {}
    adjustments = {}
    counts = Counter()
    for r, (key, ref, _, _) in zip(rows, entries(rows), strict=True):
        pred = normalize(predictions[key])
        if key in rule["excluded"]:
            counts["excluded_clips"] += 1
            counts["excluded_output"] += len(pred)
            counts["excluded_nonempty"] += bool(pred)
            counts["excluded_edits"] += distance(ref, pred)
            counts["excluded_reference"] += len(ref)
            continue
        keep.append(r)
        marks = rule["edges"].get(key, {})
        trimmed, used = bounded(ref, pred, marks)
        if used:
            adjustments[key] = list(used)
            counts["edge_clips"] += 1
            counts["edge_edits"] += len(pred) - len(trimmed)
            counts["waived_tokens"] += len(used)
        guesses[key] = trimmed
    return keep, guesses, dict(counts), adjustments


def session_metrics(rows, predictions):
    characters = sum(len(normalize(r["text"])) for r in rows)
    edits = sum(distance(normalize(r["text"]), normalize(predictions[r["id"]])) for r in rows)
    return dict(
        clips=len(rows),
        characters=characters,
        edits=edits,
        cer=edits / characters if characters else None,
    )


def paired(name, items, predictions, rule, summarize):
    raw = summarize(name, items, predictions)
    keep, adjusted, changes, waivers = evaluated(items[1], predictions, rule)
    if not keep:
        raise ValueError("No verified CW in cohort")
    result = summarize(name, (items[0], keep, items[2]), adjusted)
    if (
        raw["edits"]
        != result["edits"] + changes.get("excluded_edits", 0) + changes.get("edge_edits", 0)
        or raw["characters"] != result["characters"] + changes.get("excluded_reference", 0)
        or raw["clips"] != result["clips"] + changes.get("excluded_clips", 0)
    ):
        raise ValueError("Score change does not reconcile")
    return result, raw, dict(counts=changes, waivers=waivers)


def rules(path=EVIDENCE):
    obj = json.loads(path.read_bytes())
    if obj["amendment"] != digest(RULE) or obj["scorer"] != digest(Path(__file__)):
        raise ValueError("Rebuild verified CW evidence for the current scoring rule")
    return obj["cohorts"]
