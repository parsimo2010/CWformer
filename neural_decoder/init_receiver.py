"""Initialize a reproducible three-band receiver from a single field network."""

import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from neural_decoder.rf_pairs import sha256
from neural_decoder.train_field import make_model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", default=413812, type=int)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    ckpt = torch.load(args.source, map_location="cpu", weights_only=True)
    net = make_model("receiver", ckpt["model_state_dict"])
    package = {
        "profile": "receiver",
        "model_state_dict": net.state_dict(),
        "step": 0,
        "catalog_sha256": ckpt["catalog_sha256"],
        "config": asdict(net.config),
        "source_sha256": sha256(args.source),
        "decoder_defaults": {"beam": 1, "startup_silence_ms": 160},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(package, args.out)


if __name__ == "__main__":
    main()
