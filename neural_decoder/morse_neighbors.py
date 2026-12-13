"""Local waveform confusions for discriminative training of the CTC receiver."""

from collections import defaultdict
from functools import lru_cache

import torch
from torch.nn import functional as F

import vocab
from neural_decoder.field_data import EXTRA_TOKENS, decode_token, encode_reference
from neural_decoder.sender_timing import CODES


@lru_cache(maxsize=1)
def alphabet():
    """Map a mark sequence to its canonical training token. Collapse aliases."""
    spell = {}
    emit = {}
    for index in range(2, vocab.num_classes + len(EXTRA_TOKENS)):
        name = decode_token(index)
        marks = CODES[name.strip("<>")]
        canonical = encode_reference(name, extended=True)[1:-1]
        if len(canonical) != 1:
            raise ValueError("Expected a single Morse symbol")
        spell[index] = marks
        emit.setdefault(marks, canonical[0])
    return spell, emit


@lru_cache(maxsize=None)
def local(symbol):
    spell, emit = alphabet()
    code = spell[symbol]
    result = defaultdict(set)
    for i, mark in enumerate(code):
        before, after = code[:i], code[i + 1 :]
        other = "-" if mark == "." else "."
        for name, alt in (("weight", before + other + after), ("missing", before + after)):
            if alt in emit:
                result[name].add((emit[alt],))
            elif not alt:
                result[name].add(())
        if i and before in emit and code[i:] in emit:
            result["split"].add((emit[before], emit[code[i:]]))
    for i in range(len(code) + 1):
        for mark in ".-":
            alt = code[:i] + mark + code[i:]
            if alt in emit:
                result["extra"].add((emit[alt],))
    return tuple((k, tuple(sorted(v))) for k, v in sorted(result.items()))


def edits(labels):
    """Substitute one element, remove or add one, or change a letter gap.

    Preserve word breaks, initial and final spaces. Restrict single-element
    deletions to the interior of a word or its edge when a letter remains.
    """
    labels = tuple(labels)
    spell, emit = alphabet()
    for i, symbol in enumerate(labels):
        if symbol == 1:
            continue
        for name, choices in local(symbol):
            for alt in choices:
                if (
                    not alt
                    and (not i or labels[i - 1] == 1)
                    and (i + 1 == len(labels) or labels[i + 1] == 1)
                ):
                    continue
                yield name, labels[:i] + alt + labels[i + 1 :]
        if i + 1 < len(labels) and labels[i + 1] != 1:
            combined = spell[symbol] + spell[labels[i + 1]]
            if combined in emit:
                yield "join", labels[:i] + (emit[combined],) + labels[i + 2 :]


def candidates(labels, frames, rng, cap=5):
    """Balance edit types, using a reproducible selection independent of logits."""
    pools = defaultdict(list)
    used = {tuple(labels)}
    for name, variant in edits(labels):
        if variant in used:
            continue
        used.add(variant)
        if len(variant) + sum(i == j for i, j in zip(variant, variant[1:])) <= frames:
            pools[name].append(variant)
    result = []
    while pools and len(result) < cap:
        names = sorted(pools)
        rng.shuffle(names)
        for name in names:
            group = pools[name]
            result.append(group.pop(int(rng.integers(len(group)))))
            if not group:
                del pools[name]
            if len(result) == cap:
                return result
    return result


def contrast(log_probs, lengths, targets, rng, cap=5):
    """Contrast the full CTC mass of the literal text with its close rivals.

    Keep every reference alignment available. Use a smooth maximum over a
    balanced set of alternatives. A phrase contributes one unit regardless
    of the number of plausible changes it admits.
    """
    owners = []
    frames = []
    flat = []
    sizes = []
    correct = []
    rivals = []
    for index, (n, target) in enumerate(zip(lengths, targets, strict=True)):
        if not target:
            continue
        options = candidates(target, n, rng, cap)
        if not options:
            continue
        first = len(owners)
        for tokens in (target, *options):
            owners.append(index)
            frames.append(n)
            sizes.append(len(tokens))
            flat.extend(tokens)
        correct.append(first)
        rivals.append([*range(first + 1, len(owners)), *([-1] * (cap - len(options)))])
    if not owners:
        return log_probs.sum() * 0.0
    nll = F.ctc_loss(
        log_probs[:, owners].float(),
        torch.tensor(flat, device=log_probs.device, dtype=torch.long),
        frames,
        sizes,
        reduction="none",
    )
    # Pad absent rivals with zero mass. A 2:1 likelihood ratio is the
    # transition point for an individual competitor.
    scores = torch.cat((-0.5 * nll, nll.new_full((1,), -torch.inf)))
    margin = (
        torch.logsumexp(scores[torch.as_tensor(rivals, device=log_probs.device)], dim=1)
        - scores[correct]
        + 0.34657359
    )
    return F.softplus(margin).mean()
