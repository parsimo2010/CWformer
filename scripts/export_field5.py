"""Export the v0.5.0 greedy receiver with a 120 ms step and explicit stream state."""
import argparse
import hashlib
import json
from pathlib import Path

import onnx
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import nn

from neural_decoder.field_data import decode_token
from neural_decoder.greedy_receiver import acoustic_model
from neural_decoder.rope import apply_rope


class Rotation(nn.Module):
    """Evaluate only the six new positions, with no baked session length."""

    def __init__(self, dim):
        super().__init__()
        self.register_buffer("freq", 1 / 10000 ** (torch.arange(0, dim, 2).float() / dim))

    def forward(self, q, k, offset):
        angle = (offset + torch.arange(6))[:, None] * self.freq
        tables = angle.cos(), angle.sin()
        return apply_rope(q, *tables), apply_rope(k, *tables)


def dft(window, size):
    # Fixed real projections keep all three apertures portable to WASM.
    angles = torch.outer(torch.arange(len(window)).double(), torch.arange(size // 2 + 1).double())
    angles *= 2 * torch.pi / size
    return torch.cat((angles.cos(), angles.sin()), 1).float() * window[:, None]


class Receiver(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        front = model.mel_frontend
        self.register_buffer("short", dft(front.short_window, 200))
        self.register_buffer("long", dft(front.long_window, 512))
        self.register_buffer("fast", dft(front.fast_window, 512))
        for layer in model.encoder.layers:
            layer.mha.rope = Rotation(layer.mha.d_k)

    def features(self, audio):
        frames = audio[torch.arange(12)[:, None] * 80 + torch.arange(512)][None]

        def power(x, matrix):
            real, imag = (x @ matrix).chunk(2, -1)
            return real.square() + imag.square()

        short = power(frames[..., 156:356], self.short)
        long = power(frames, self.long)
        fast = power(frames[..., 200:312], self.fast)
        bands = []
        for i in range(3):
            bins = slice(10 + 64 * i, 122 + 64 * i)
            mel = short[..., 25*i:] @ self.model.mel_frontend.basis[:, :101-25*i].T
            bands.extend([mel, long[..., bins], fast[..., bins]])
        return (torch.cat(bands, -1) + 1e-6).log()

    def forward(self, audio, pos, levels, bands, carrier, sub1, sub2, *layers):
        state = dict(pos_offset=pos, band_state=(levels, bands), carrier_state=carrier,
                     sub_buf1=sub1, sub_buf2=sub2, conv_buffers=layers[2::3],
                     kv_caches=list(zip(layers[::3], layers[1::3])))
        scores, s = self.model.forward_streaming(self.features(audio), state)
        return (scores[:, 0], *flatten(s).values())


def flatten(s):
    levels, bands = s["band_state"]
    result = dict(pos=s["pos_offset"], levels=levels, bands=bands, carrier=s["carrier_state"],
                  sub1=s["sub_buf1"], sub2=s["sub_buf2"])
    for i, ((k, v), conv) in enumerate(zip(s["kv_caches"], s["conv_buffers"])):
        # Slice unconditionally, including when tracing a short initial cache.
        result[f"k{i}"] = k[:, :, -250:]
        result[f"v{i}"] = v[:, :, -250:]
        result[f"conv{i}"] = conv
    return result


@torch.no_grad()
def export(model, out):
    out.mkdir(parents=True, exist_ok=True)
    # Consume the first 12 all-quiet spectral frames once, before replacing RoPE.
    silence = torch.zeros(1, 1392)
    features, _ = model.mel_frontend.compute_streaming(silence, silence[:, :0])
    scores, s = model.forward_streaming(features, model.init_streaming_state())
    if not (scores.argmax(-1) <= 1).all():
        raise ValueError("Startup contains more than blanks and suppressed leading spaces")
    state = flatten(s)
    state["pos"] = torch.tensor([state["pos"]], dtype=torch.float32)
    with (out / "initial.bin").open("wb") as f:
        for tensor in state.values():
            f.write(tensor.numpy().astype("<f4").tobytes())
    dims = {k: list(v.shape) for k, v in state.items()}
    tokens = [""] + [decode_token(i) for i in range(1, model.config.num_classes)]
    (out / "receiver.json").write_text(json.dumps(dict(state=dims, tokens=tokens)) + "\n")
    dynamic = {"carrier": {1: "past"}, "next_carrier": {1: "new_past"}}
    for name in state:
        if name.startswith(("k", "v")):
            dynamic[name] = {2: "cached"}
            dynamic["next_" + name] = {2: "updated"}

    def expm1(g, x):
        return g.op("Sub", g.op("Exp", x), g.op("Constant", value_t=torch.tensor(1.)))

    def logaddexp(g, x, y):
        m = g.op("Max", x, y)
        delta = g.op("Neg", g.op("Abs", g.op("Sub", x, y)))
        return g.op("Add", m, g.op("Softplus", delta))

    torch.onnx.register_custom_op_symbolic("aten::expm1", expm1, 18)
    torch.onnx.register_custom_op_symbolic("aten::logaddexp", logaddexp, 18)
    try:
        torch.onnx.export(Receiver(model).eval(), (silence[0], *state.values()), out / "fp32.onnx",
                          input_names=["audio", *state], output_names=["scores", *("next_"+k for k in state)],
                          dynamic_axes=dynamic, opset_version=18, dynamo=False)
    finally:
        torch.onnx.unregister_custom_op_symbolic("aten::expm1", 18)
        torch.onnx.unregister_custom_op_symbolic("aten::logaddexp", 18)
    graph = onnx.load(out / "fp32.onnx")
    onnx.checker.check_model(graph)
    weights = {w.name for w in graph.graph.initializer}
    for mode in ("ff", "int8"):
        names = [n.name for n in graph.graph.node if n.op_type == "MatMul" and n.input[1] in weights
                 and "/encoder/" in n.name and (mode == "int8" or "/ff" in n.name)]
        if not names:
            raise ValueError("No encoder projections matched")
        print(mode, len(names), "projections")
        quantize_dynamic(out / "fp32.onnx", out / (mode+".onnx"), nodes_to_quantize=names,
                         weight_type=QuantType.QInt8, per_channel=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != (
        "25fd206ce7a5817a075396ae2c731dd690fd143d9ed701a3a767e0d57cae50ee"
    ):
        p.error("Expected the released v0.5.0 checkpoint")
    export(acoustic_model(args.checkpoint), args.out)
