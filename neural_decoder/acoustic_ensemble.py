"""Two streaming acoustic networks on one aligned RF feature grid."""

import argparse
from dataclasses import asdict, replace
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class AcousticEnsemble(nn.Module):
    def __init__(self, networks, second_weight):
        super().__init__()
        if len(networks) != 2 or not 0 < second_weight < 1:
            raise ValueError("Two networks and a mixture weight strictly between zero and one are required")
        self.networks = nn.ModuleList(networks)
        features = [m.config.mel for m in networks]
        if (
            not all(c.dual_aperture for c in features)
            or len({(c.sample_rate, c.hop_length) for c in features}) != 1
        ):
            raise ValueError("Acoustic ensemble members must share the native spectral frame grid")
        self.front = max(range(2), key=lambda i: features[i].n_mels)
        self.config = replace(
            networks[self.front].config, num_classes=max(m.config.num_classes for m in networks)
        )
        self.log_weights = math.log1p(-second_weight), math.log(second_weight)

    @property
    def mel_frontend(self):
        return self.networks[self.front].mel_frontend

    def mix(self, outputs):
        width = self.config.num_classes
        first, second = [F.pad(x.float(), (0, width - x.shape[-1]), value=-math.inf) for x in outputs]
        return torch.logaddexp(first + self.log_weights[0], second + self.log_weights[1])

    def forward_features(self, frames, lengths=None):
        outputs = [m.forward_features(frames[..., : m.config.mel.n_mels], lengths) for m in self.networks]
        return self.mix([x for x, _ in outputs]), outputs[0][1]

    def init_streaming_state(self, device=torch.device("cpu")):
        return [m.init_streaming_state(device) for m in self.networks]

    def forward_streaming(self, frames, state):
        outputs = [
            m.forward_streaming(frames[..., : m.config.mel.n_mels], s) for m, s in zip(self.networks, state)
        ]
        return self.mix([x for x, _ in outputs]), [s for _, s in outputs]


def main():
    from neural_decoder.select_field import digest
    from neural_decoder.train_field import load_model

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--second-weight", required=True, type=float)
    args = p.parse_args()
    paths = [args.first, args.second]
    members = [torch.load(path, map_location="cpu", weights_only=True, mmap=True) for path in paths]
    # Older field checkpoints identify the catalog by path.
    hashes = [m.get("catalog_sha256") or digest(Path(m["args"]["catalog"])) for m in members]
    if len(set(hashes)) != 1:
        raise ValueError("Member catalogs differ")
    if any(m["profile"] == "ensemble" for m in members):
        raise ValueError("Choose individual acoustic checkpoints")
    model = AcousticEnsemble([load_model(path, torch.device("cpu")) for path in paths], args.second_weight)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    torch.save(
        dict(
            profile="ensemble",
            members=[m["profile"] for m in members],
            second_weight=args.second_weight,
            parents=[digest(p) for p in paths],
            config=asdict(model.config),
            step=[m["step"] for m in members],
            catalog_sha256=hashes[0],
            model_state_dict=model.state_dict(),
        ),
        args.output,
    )


if __name__ == "__main__":
    main()
