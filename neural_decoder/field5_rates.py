"""Separate learning rates for the lower signal analysis and upper transcription layers."""


def learning_groups(model, scale):
    """Scale the receiver, subsampling and first six of twelve encoder layers."""
    if not 0.0 <= scale <= 3.0:
        raise ValueError("Invalid lower learning rate scale")
    if scale == 1.0:
        return model.parameters()
    layers = model.encoder.layers
    if len(layers) != 12:
        raise ValueError("Expected one 12-layer receiver")
    upper_ids = {id(p) for m in (model.ctc_head, *layers[6:]) for p in m.parameters()}
    lower, upper = [], []
    for p in model.parameters():
        (upper if id(p) in upper_ids else lower).append(p)
    if not lower or len(upper) != len(upper_ids):
        raise ValueError("Missing lower or upper parameters")
    return [dict(params=lower, lr_scale=scale), dict(params=upper, lr_scale=1.0)]


def set_rate(opt, lr):
    for group in opt.param_groups:
        group["lr"] = lr * group.get("lr_scale", 1.0)
