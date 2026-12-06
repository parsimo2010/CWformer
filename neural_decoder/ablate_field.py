"""Measure which signal paths a trained network uses on the original validation recordings."""

import argparse
import json
from pathlib import Path

from scipy.signal import butter, sosfilt
import torch
from torch.nn import functional as F

from neural_decoder.field_data import Features, catalog, read_clip
from neural_decoder.field_eval import score, transcribe
from neural_decoder.select_field import digest
from neural_decoder.train_field import load_model, pack


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--challenge", type=Path, help="Use the validation stress clips")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model = load_model(args.checkpoint, torch.device("cpu"))
    front = Features(model.config.mel)
    clips, info = catalog(args.catalog)
    root = args.catalog.parent
    if args.challenge:
        from neural_decoder.field_challenge import load_challenge

        clips, _ = load_challenge(args.challenge, info["sha256"], "valid")
        root = args.challenge.parent
    clips = sorted((c for c in clips if c.split == "valid"), key=lambda c: c.frames / c.rate)
    if not hasattr(model, "ctc_head"):
        parser.error("Supply an individual acoustic network for component ablations")
    variants = ["full", "400–1000 Hz"]
    if model.config.mel.dual_aperture:
        variants.append("no spectral residual")
    if model.carrier is not None:
        variants.append("no carrier embedding")
    if hasattr(model.ctc_head, "spelling"):
        variants.append("direct CTC only")
    guesses = {name: {} for name in variants}
    for start in range(0, len(clips), 4):
        group = clips[start : start + 4]
        waves = [read_clip(root, c) for c in group]

        def features(narrow):
            rows = []
            for c, x in zip(group, waves):
                if narrow:
                    x = sosfilt(butter(4, [400, 1000], btype="bandpass", fs=c.rate, output="sos"), x).astype(
                        "float32"
                    )
                rows.append((front(x, c.rate), [], c.id))
            return pack(rows)[:2]

        full, lengths = features(False)
        narrow, _ = features(True)
        for name in variants:
            hooks = []
            if name == "no carrier embedding":
                hooks.append(
                    model.carrier.register_forward_hook(
                        lambda _, ins, out: (torch.zeros_like(out[0]), *out[1:])
                    )
                )
            elif name == "no spectral residual":
                hooks.append(
                    model.spectral_residual.register_forward_hook(lambda _, ins, out: ins[0][..., :40])
                )
            elif name == "direct CTC only":
                hooks.append(
                    model.ctc_head.register_forward_hook(
                        lambda m, ins, out: F.linear(ins[0], m.weight, m.bias).float().log_softmax(-1)
                    )
                )
            try:
                preds = (
                    model.forward_features(narrow if name == "400–1000 Hz" else full)[0]
                    .transpose(0, 1)
                    .numpy()
                )
                for c, lp, n in zip(group, preds, lengths):
                    guesses[name][c.id] = transcribe(lp[:n], model, 1)
            finally:
                for hook in hooks:
                    hook.remove()
    report = dict(
        catalog=info["sha256"],
        checkpoint=digest(args.checkpoint),
        scores={name: score(clips, hyp) for name, hyp in guesses.items()},
    )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print({name: values["all"]["edits"] for name, values in report["scores"].items()})


if __name__ == "__main__":
    main()
