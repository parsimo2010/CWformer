"""Practice channel acquisition on the partial first or last key of a real training extract."""

from neural_decoder.field5_data import ledger, read
from neural_decoder.field_data import decode_token
from neural_decoder.rf_pairs import sha256


def take_edge(wave, labels, bounds, left, point):
    """Cut through one physical mark. Keep the complete keys and existing internal spaces."""
    if len(labels) < 5 or labels[0] != 1 or labels[-1] != 1:
        raise ValueError("Edge training needs padded keyed targets")
    where = [i for i, k in enumerate(labels) if k != 1]
    if len(where) < 3 or len(where) != len(bounds):
        raise ValueError("Incomplete keying guide")
    key = bounds[0 if left else -1]
    if not any(a < point < b for a, b in key):
        raise ValueError("Cut outside the target key")
    if left:
        wave = wave[point:]
        labels = [1, *labels[where[1] :]]
    else:
        wave = wave[:point]
        labels = [*labels[: where[-2] + 1], 1]
    if not len(wave) or len(labels) < 4 or labels[1] == 1 or labels[-2] == 1:
        raise ValueError("Invalid partial first or last character")
    return wave, labels, "".join(decode_token(k) for k in labels[1:-1])


def mark_edges(guide, frames):
    if not guide["relative"]:
        raise ValueError("Need clip-relative marks")
    result = []
    prev = -1
    for group in guide["edges"]:
        marks = []
        for a, b, pattern in group:
            lo, hi = round(8000 * a), round(8000 * b)
            if not (prev <= lo < hi <= frames and pattern in (".", "-")):
                raise ValueError("Invalid edge guide")
            marks.append((lo, hi))
            prev = hi
        if not marks:
            raise ValueError("Missing keyed element")
        result.append(marks)
    return result


class PartialEdges:
    def __init__(self, survey):
        targets = {c.id: (c, sum(k != 1 for k in labels)) for _, c, labels in survey.rows}
        self.edges = {}
        for folder in dict.fromkeys(d for d, _, _ in survey.rows):
            evidence = folder / "evidence.jsonl.gz"
            if sha256(evidence) != read(folder / "lock.json")["evidence"]:
                raise ValueError("Training guides changed")
            for row in ledger(evidence):
                entry = targets.pop(row["id"], None)
                if entry is None:
                    continue
                c, count = entry
                if c.split != "train" or row["pcm_sha256"] != c.sha:
                    raise ValueError("Unexpected training example")
                if count < 3:
                    continue
                bounds = mark_edges(row["guide"], c.frames)
                if len(bounds) != count:
                    raise ValueError("Different number of labels and keys")
                self.edges[c.id] = bounds
        if targets:
            raise ValueError("Missing train-only clip evidence")

    def example(self, audio, c, labels, rng, usage, probability):
        bounds = self.edges.get(c.id)
        if bounds is None or rng.random() >= probability:
            return audio, labels, c.text
        left = bool(rng.integers(2))
        key = bounds[0 if left else -1]
        # Bias toward a short partial key. Avoid rewarding the deletion of an intact key.
        groups = key if left else key[::-1]
        mark = groups[-1] if rng.random() < 0.5 else groups[int(rng.integers(len(groups)))]
        a, b = mark
        if b - a < 8:
            return audio, labels, c.text
        point = a + round(float(rng.uniform(0.25, 0.75)) * (b - a))
        usage["partial_first" if left else "partial_last"] += 1
        return take_edge(audio, labels, bounds, left, point)
