"""Audit RF errors, greedy confidence and the released v3 contextual search on cached v5 frames."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import torch

from evaluation.run import aggregate, normalize, score
from neural_decoder.field_data import decode_token
from neural_decoder.latency_eval import edit_alignment
from neural_decoder.listen_field import PrefixCTC
from neural_decoder.text_prior import prior_from_state


def breakdown(ref, hyp, counts, examples):
    for i, j in edit_alignment(ref, hyp):
        if i is not None and j is not None and ref[i] == hyp[j]:
            continue
        category = "insert" if i is None else "delete" if j is None else "substitute"
        if (i is not None and ref[i] == " ") or (j is not None and hyp[j] == " "):
            category += "_space"
        counts[category] += 1
        examples.setdefault(category, [ref, hyp])


def confidence(scores, ref, hyp, counts):
    # A prosign has one posterior even when the display uses multiple characters.
    emitted = []
    last = 0
    for frame in scores:
        idx = frame.argmax()
        if idx and idx != last and decode_token(idx).strip():
            emitted.append((normalize(decode_token(idx)), float(np.exp(frame[idx]))))
        last = idx
    reference = re.findall(r"<[A-Z]+>|[^ ]", ref)
    observed = [token for token, _ in emitted]
    if "".join(observed) != hyp.replace(" ", ""):
        raise ValueError("Cache and transcript disagree")
    for i, j in edit_alignment(reference, observed):
        if j is not None:
            key = "low" if emitted[j][1] < .7 else "high"
            counts[key] += 1
            if i is None or reference[i] != observed[j]:
                counts[key+"_errors"] += 1


def token_counts(ref, hyp, counts):
    a, b = ref.split(), hyp.split()
    for i, j in edit_alignment(a, b):
        if i is None:
            continue
        if re.fullmatch(r"[A-Z0-9]{1,3}[0-9][A-Z]{1,4}", a[i]) and re.search("[A-Z]", a[i][:-1]) and not a[i].startswith("5NN"):
            group = "callsign"
        elif re.fullmatch(r"5NN[0-9]*|[0-9]+[ANT]?", a[i]):
            group = "numeric"
        else:
            continue
        counts[group] += 1
        if j is None or a[i] != b[j]:
            counts[group+"_misses"] += 1


def analyse(report, cache, checkpoint):
    torch.set_num_threads(1)
    data = torch.load(checkpoint, map_location="cpu", weights_only=False)
    prior = prior_from_state(data["prior_state"])
    defaults = data["decoder_defaults"]
    groups = {"greedy": [], "context": []}
    counts = {k: Counter() for k in groups}
    errors, examples, bins, changes = Counter(), {}, Counter(), Counter()
    for row in report["samples"]:
        key = hashlib.sha256(row["id"].encode()).hexdigest()
        with np.load(cache / (key+".npz")) as file:
            scores = file["scores"]
            if normalize(str(file["text"])) != row["hypothesis"]:
                raise ValueError("Wrong prediction cache")
        ref, hyp = row["reference"], row["hypothesis"]
        breakdown(ref, hyp, errors, examples)
        confidence(scores, ref, hyp, bins)
        beam = PrefixCTC(defaults["beam"], 16, prior, defaults["prior_weight"])
        text = normalize("".join(decode_token(t) for t in beam.feed(scores)+beam.flush()))
        other = score(dict(id=row["id"], text=ref), text)
        delta = other["character_edits"] - row["character_edits"]
        changes["better" if delta < 0 else "worse" if delta > 0 else "equal"] += 1
        for name, sample in (("greedy", row), ("context", other)):
            groups[name].append(sample)
            token_counts(ref, sample["hypothesis"], counts[name])
    return dict(search=defaults, errors=errors, examples=examples, confidence=bins, changes=changes,
                scores={k: dict(**aggregate(v), **counts[k]) for k, v in groups.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("v3_single", type=Path)
    a = p.parse_args()
    print(json.dumps(analyse(json.loads(a.report.read_bytes()), a.cache, a.v3_single), indent=2))
