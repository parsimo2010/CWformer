"""Auxiliary CTC supervision on Morse marks and character/word boundaries."""

import torch
from torch.nn import functional as F

from morse_generator import MORSE_TABLE
from neural_decoder.alphabet import EXTENDED_CODES

from neural_decoder.field_data import decode_token

CODES = MORSE_TABLE | EXTENDED_CODES


def element_target(ids):
    result = []
    for token in ids:
        name = decode_token(token).strip("<>")
        if name == " ":
            if result:
                result[-1] = 4
            continue
        code = CODES[name]
        result.extend(1 if mark == "." else 2 for mark in code)
        result.append(3)
    return result[:-1]


def element_ctc(logits, rows, lengths):
    targets = [element_target(tokens) for _, tokens, _ in rows]
    # Short crops at high speed can fit literal CTC but lack enough mark frames.
    usable = [
        i for i, y in enumerate(targets) if len(y) + sum(a == b for a, b in zip(y, y[1:])) <= lengths[i]
    ]
    if not usable:
        return logits.sum() * 0
    flat = [c for i in usable for c in targets[i]]
    probs = logits[:, usable].log_softmax(-1, dtype=torch.float32)
    return F.ctc_loss(
        probs,
        torch.tensor(flat, device=logits.device, dtype=torch.long),
        [lengths[i] for i in usable],
        [len(targets[i]) for i in usable],
        reduction="sum",
    ) / max(len(flat), 1)
