"""Average compatible field checkpoints into one inference model."""

import argparse
import hashlib
from pathlib import Path

import torch
from neural_decoder.checkpoint_io import load_checkpoint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("inputs", type=Path, nargs="+")
    p.add_argument("--ema", action="store_true", help="Export or average the saved exponential moving averages")
    p.add_argument(
        "--spelling-offset",
        type=float,
        default=0.0,
        help="Add a validation calibration offset to the mark-spelling gate logit",
    )
    args = p.parse_args()
    state, parents = {}, []
    profile = None
    metadata = {}
    for path in args.inputs:
        ckpt = load_checkpoint(path)
        weights = ckpt["model_state_dict"]
        if args.ema:
            from neural_decoder.train_field import make_model
            params = make_model(ckpt["profile"]).named_parameters()
            for (name, parameter), avg in zip(params, ckpt["ema"], strict=True):
                if parameter.shape != avg.shape:
                    raise ValueError(f"EMA shape mismatch for {name}")
                weights[name] = avg
        if profile is not None and (profile != ckpt["profile"] or weights.keys() != state.keys()):
            raise ValueError("Average only matching architectures and feature grids")
        profile = ckpt["profile"]
        if "catalog_sha256" in metadata and metadata["catalog_sha256"] != ckpt.get("catalog_sha256"):
            raise ValueError("Cannot average models trained on different catalog partitions")
        metadata = {k: ckpt[k] for k in ("catalog_sha256", "config", "step") if k in ckpt}
        with path.open("rb") as f:
            parents.append(hashlib.file_digest(f, "sha256").hexdigest())
        for key, value in weights.items():
            if key not in state:
                state[key] = value.clone()
            elif value.is_floating_point():
                state[key].add_(value)
            elif not torch.equal(state[key], value):
                raise ValueError(f"Buffer mismatch for {key}")
    for value in state.values():
        if value.is_floating_point():
            value.div_(len(parents))
    if args.spelling_offset:
        state["ctc_head.mix.bias"].add_(args.spelling_offset)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    torch.save(
        dict(
            profile=profile,
            model_state_dict=state,
            parents=parents,
            spelling_offset=args.spelling_offset,
            **metadata,
        ),
        args.output,
    )


if __name__ == "__main__":
    main()
