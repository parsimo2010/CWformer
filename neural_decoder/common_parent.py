"""Initialize one continuous acoustic network between two related training snapshots."""

import math

import torch


def initialize(base, other, fraction):
    if not math.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError("Second checkpoint weight must be strictly between zero and one")

    # Checkpoints before the optional mark context predate this nullable field.
    def layout(row):
        if not isinstance(row.get("config"), dict):
            raise ValueError("Expected a checkpoint config")
        return (
            row["profile"],
            row["catalog_sha256"],
            {"mark_context_frames": None, **row["config"]},
        )

    if layout(base) != layout(other):
        raise ValueError("Initial networks have different layouts or data ancestry")
    if base["profile"] != "receiver-quiet":
        raise ValueError("Use the quiet-level receiver")
    a, b = base["model_state_dict"], other["model_state_dict"]
    if a.keys() != b.keys():
        raise ValueError("Initial parameters differ")
    result = {}
    for name, x in a.items():
        y = b[name]
        if x.shape != y.shape or x.dtype != y.dtype:
            raise ValueError("Initial tensor mismatch at " + name)
        if x.is_floating_point():
            if x.dtype != torch.float32:
                raise ValueError("Use full-precision initial weights")
            z = torch.lerp(x, y, fraction)
            if not torch.isfinite(z).all():
                raise ValueError("Invalid parameter value at " + name)
            result[name] = z
        elif torch.equal(x, y):
            result[name] = x.clone()
        else:
            raise ValueError("Nonfloating state disagrees at " + name)
    return result
