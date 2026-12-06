"""Train a small character predictor on capture-isolated literal text and QSO replay."""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from neural_decoder.field_data import EXTRA_TOKENS, catalog, encode_reference
from qso_corpus import QSOCorpusGenerator

HISTORY = 8
CLASSES = max(EXTRA_TOKENS.values()) + 1


class TextPrior(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(CLASSES, 32)
        self.predict = nn.Sequential(
            nn.Flatten(), nn.Linear(HISTORY * 32, 192), nn.SiLU(), nn.Linear(192, CLASSES)
        )

    def forward(self, ids):
        return self.predict(self.embedding(ids))

    def scorer(self, unigram):
        @lru_cache(maxsize=1024)
        @torch.no_grad()
        def score(context):
            padded = (0,) * (HISTORY - len(context)) + context
            logits = self(torch.tensor([padded]))[0].log_softmax(-1)
            return (logits - unigram).clamp(-4.0, 4.0).numpy()

        return score


def load_prior(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    return prior_from_state(data)


def prior_from_state(data):
    net = TextPrior().eval()
    net.load_state_dict(data["weights"])
    return net.scorer(data["log_unigram"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--steps", type=int, default=1000)
    args = p.parse_args()
    clips, info = catalog(args.catalog)
    torch.set_num_threads(2)
    torch.manual_seed(9281)
    rng = np.random.default_rng(9281)
    qso = QSOCorpusGenerator(seed=9281)
    field = [encode_reference(c.text, extended=True) for c in clips if c.split == "train"]
    synth = [encode_reference(qso.generate(5, 64), synthetic=True, extended=True) for _ in range(10000)]
    random = [
        encode_reference(
            " ".join(
                "".join(rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"), size=rng.integers(2, 8)))
                for _ in range(3)
            )
        )
        for _ in range(2500)
    ]

    def windows(rows):
        return np.concatenate(
            [np.lib.stride_tricks.sliding_window_view([0] * HISTORY + row, HISTORY + 1) for row in rows]
        )

    pools = [windows(rows) for rows in (field, synth, random)]
    batches = (112, 96, 48)
    counts = sum(
        np.bincount(pool[:, -1], minlength=CLASSES) * (size / len(pool)) for pool, size in zip(pools, batches)
    )
    unigram = torch.tensor(np.log((counts + 0.01) / (counts.sum() + 0.01 * CLASSES)), dtype=torch.float32)
    model = TextPrior()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    for step in range(args.steps):
        batch = torch.from_numpy(
            np.concatenate([pool[rng.integers(len(pool), size=n)] for pool, n in zip(pools, batches)])
        ).long()
        opt.zero_grad()
        loss = F.cross_entropy(model(batch[:, :-1]), batch[:, -1], label_smoothing=0.03)
        loss.backward()
        opt.step()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    torch.save(dict(weights=model.state_dict(), log_unigram=unigram, catalog=info["sha256"]), args.out)
    print("Training windows", [len(pool) for pool in pools], "final cross entropy", float(loss.detach()))


if __name__ == "__main__":
    main()
