"""Training-only contrasts for known CW spaces and real keying in receiver noise."""

import math

import numpy as np
import torch
from torch.nn import functional as F

from neural_decoder.field5_audio import background, band
from neural_decoder.field5_data import ledger, read
from neural_decoder.rf_pairs import sha256


def spacing_choices(target):
    """Index a toggle by the right-hand symbol in a padded CTC target."""
    if len(target) < 4 or target[0] != 1 or target[-1] != 1:
        return []
    return [(i, target[i - 1] == 1) for i in range(2, len(target) - 1) if target[i] != 1]


def alternatives(target, limit, rng):
    """Balance missing and spurious spaces. Edge spaces are always unchanged."""
    choices = spacing_choices(target)
    positive = [c for c in choices if c[1]]
    negative = [c for c in choices if not c[1]]
    rng.shuffle(positive)
    rng.shuffle(negative)
    for i in range(min(len(choices), limit)):
        pool = (positive if i % 2 == 0 else negative) or positive or negative
        j, space = pool.pop()
        yield (
            tuple(target[: j - 1]) + tuple(target[j:])
            if space
            else tuple(target[:j]) + (1,) + tuple(target[j:])
        )


def contrast(logits, lengths, targets, rng, limit=4):
    """Posterior odds of correct internal gaps vs otherwise identical keying.

    Marginalize alignment with CTC instead of assuming the network emits at
    key-up. False insertions and omissions have identical cost.
    """
    owners = []
    tokens = []
    sizes = []
    frames = []
    original = []
    wrong = []
    for i, (n, y) in enumerate(zip(lengths, targets, strict=True)):
        variants = [
            v
            for v in alternatives(y, limit, rng)
            if len(v) + sum(a == b for a, b in zip(v, v[1:])) <= n
        ]
        if not variants:
            continue
        first = len(owners)
        for v in [y, *variants]:
            owners.append(i)
            tokens.extend(v)
            sizes.append(len(v))
            frames.append(n)
        original.extend([first] * len(variants))
        wrong.extend(range(first + 1, len(owners)))
    if not wrong:
        return logits.new_zeros(())
    dev = logits.device
    nll = F.ctc_loss(
        logits[:, owners].float(),
        torch.tensor(tokens, device=dev, dtype=torch.long),
        frames,
        sizes,
        reduction="none",
    )
    return F.softplus((nll[original] - nll[wrong]) * 0.5).mean()


def guides(survey):
    """Load physical marks only after the train-only selection is complete."""
    needed = {c.id: c for _, c, _ in survey.rows}
    result = {}
    for folder in dict.fromkeys(f for f, _, _ in survey.rows):
        path = folder / "evidence.jsonl.gz"
        if sha256(path) != read(folder / "lock.json")["evidence"]:
            raise ValueError("Altered physical evidence")
        for r in ledger(path):
            c = needed.pop(r["id"], None)
            if c is None:
                continue
            g = r["guide"]
            if c.split != "train" or not g["relative"] or r["pcm_sha256"] != c.sha:
                raise ValueError("Wrong guide")
            p = np.array([(a, b) for k in g["edges"] for a, b, _ in k], dtype="f")
            if (
                not len(p)
                or p.min() < 0
                or p.max() > c.frames / 8000 + 1e-4
                or np.any(np.diff(p.ravel()) < 0)
            ):
                raise ValueError("Nonmonotonic mark sequence")
            result[c.id] = (p, float(g["pitch"]))
    if needed:
        raise ValueError("Missing physical evidence")
    return result


def interfere(audio, marks, hz, db, rng, noise_bank):
    """Mix calibrated additional band noise without erasing mark timing."""
    if not math.isfinite(hz) or not 300 < hz < 1250:
        raise ValueError("Unexpected receiver pitch")
    n = len(audio)
    intervals = np.rint(marks * 8000).astype(int)
    # Robust level estimate near mark centers, independent of gap occupancy.
    central = intervals.mean(axis=1).astype(int)
    radius = np.minimum(40, (intervals[:, 1] - intervals[:, 0]) // 4)
    power = np.median(
        [np.mean(audio[max(0, i - r) : min(n, i + r + 1)] ** 2) for i, r in zip(central, radius)]
    )
    if not np.isfinite(power) or power <= 1e-12:
        return audio
    noise, _, _ = background(rng, n, hz, noise_bank, float(rng.uniform(260, 680)))
    noise_power = float(np.mean(band(noise, hz, 250) ** 2))
    y = audio + noise * math.sqrt(power * 10 ** (-db / 10) / max(noise_power, 1e-12))
    return (y / max(1, np.max(abs(y)) / 0.99)).astype("f")


class CarrierTargets:
    """Supervise only the selected training station and its internal gaps."""

    def __init__(self, survey, bank):
        self.guide = guides(survey)
        self.bank = bank
        self.batch = []

    def perturb(self, x, c, hz_shift, rng, usage, chance):
        marks, hz = self.guide[c.id]
        hz += hz_shift
        self.batch.append((marks, hz))
        # Already weak or unknown levels remain unchanged. The added ratio
        # describes injected noise, not the resulting SNR including the RF bed.
        if chance and c.snr is not None and c.snr > 5 and rng.random() < chance:
            ratio = float(rng.uniform(-3.5 if (c.wpm or 50) < 30 else 1.5, 9))
            usage["added_receiver_noise"] += 1
            usage["added_noise_below_0"] += int(ratio < 0)
            return interfere(x, marks, hz, ratio, rng, self.bank)
        return x

    def loss(self, key, pitch, *, annotations=None):
        batch = self.batch if annotations is None else annotations
        if len(batch) != key.size(0):
            raise ValueError("Carrier annotation mismatch")
        selected = np.zeros(tuple(key.shape), dtype="f")
        active = np.zeros_like(selected)
        carrier = []
        for i, (marks, hz) in enumerate(batch):
            times = np.arange(key.size(1)) * 0.01 - 0.16
            center = np.searchsorted(marks.ravel(), times, side="right")
            active[i] = center % 2 == 1
            # Exclude padding and uncertain edges of the reviewed passage.
            selected[i] = (times >= marks[0, 0] - 0.015) & (times <= marks[-1, 1] + 0.015)
            carrier.append(hz)
        mask = torch.as_tensor(selected, device=key.device)
        down = torch.as_tensor(active, device=key.device)
        key_loss = F.binary_cross_entropy_with_logits(key.float(), down, reduction="none")
        f = torch.arange(10, 122, device=key.device) * (8000 / 512)
        delta = f[None, :] - torch.tensor(carrier, device=key.device)[:, None]
        evidence = (-0.5 * (delta / 17) ** 2).softmax(-1)
        pitch_loss = -(pitch.float().log_softmax(-1) * evidence[:, None, :]).sum(-1)
        return (mask * key_loss).sum() / mask.sum().clamp_min(1) + 0.18 * (
            down * pitch_loss
        ).sum() / down.sum().clamp_min(1)
