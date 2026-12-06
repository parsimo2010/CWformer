"""Time exact Conformer convolution alternatives on the local AMD GPU."""

import argparse
import json
import time

import torch
import torch.nn.functional as F


def depthwise_nhwc(x, weight, bias):
    """Reuse the NCHW API with channels-last storage for the 2-D equivalent."""
    q = x.unsqueeze(2).contiguous(memory_format=torch.channels_last)
    w = weight.unsqueeze(2).contiguous(memory_format=torch.channels_last)
    return F.conv2d(q, w, bias, groups=x.shape[1]).squeeze(2)


def depthwise_unfold(x, weight, bias):
    # Weight is cross-correlation, so no filter reversal.
    return torch.einsum("bdtk,dk->bdt", x.unfold(2, weight.shape[2], 1), weight[:, 0]) + bias[None, :, None]


def pointwise_linear(x, weight, bias):
    return F.linear(x.transpose(1, 2), weight[:, :, 0], bias).transpose(1, 2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--model", choices=("warm", "compact"))
    args = p.parse_args()
    torch.set_num_threads(2)
    if not torch.cuda.is_available() or torch.version.hip is None:
        raise RuntimeError("This benchmark requires an AMD ROCm GPU")
    if args.model:
        return model_benchmark(args.model, args.repeat)
    for d, t, b, k in [(256, 96, 12, 63), (128, 128, 12, 49)]:
        for name, fn in [
                ("depthwise1d", lambda x, w, z: F.conv1d(x, w, z, groups=d)),
                ("depthwise_nhwc", depthwise_nhwc), ("depthwise_unfold", depthwise_unfold),
                ("pointwise1d", F.conv1d), ("pointwise_linear", pointwise_linear)]:
            point = name.startswith("pointwise")
            q = torch.randn(b, d, t if point else t + k - 1, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            w = torch.randn(d * 2, d, 1, device="cuda", dtype=q.dtype, requires_grad=True) if point else torch.randn(
                d, 1, k, device="cuda", dtype=q.dtype, requires_grad=True)
            z = torch.randn(w.shape[0], device="cuda", dtype=q.dtype, requires_grad=True)
            def do():
                return torch.autograd.grad(fn(q, w, z).float().square().mean(), (q, w, z))
            for _ in range(2):
                do()
            torch.cuda.synchronize()
            clock = time.perf_counter()
            for _ in range(args.repeat):
                g = do()
            torch.cuda.synchronize()
            ms = 1000 * (time.perf_counter() - clock) / args.repeat
            print(json.dumps({"d": d, "frames": t, "op": name, "forward_backward_ms": ms,
                              "finite": all(bool(torch.isfinite(grad).all()) for grad in g)}), flush=True)


def model_benchmark(profile, repeat):
    from neural_decoder.train_field import make_model
    for variant in ("bf16-default", "bf16-nhwc", "bf16-math", "fp32-default"):
        net = make_model(profile).to("cuda", memory_format=torch.channels_last).train()
        if variant == "bf16-nhwc":
            for layer in net.encoder.layers:
                conv = layer.conv.depthwise
                conv.forward = lambda x, c=conv: depthwise_nhwc(x, c.weight, c.bias)
        opt = torch.optim.AdamW(net.parameters(), foreach=True)
        x = torch.randn(12, 192, net.config.mel.n_mels, device="cuda")
        y = torch.tensor(list(range(2, 17)) * 12, device="cuda")
        results = []
        from torch.nn.attention import sdpa_kernel, SDPBackend
        from contextlib import nullcontext
        ctx = lambda: sdpa_kernel(SDPBackend.MATH) if variant.endswith("math") else nullcontext()
        for rep in range(repeat + 1):
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with ctx(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=variant.startswith("bf16")):
                logp, _ = net.forward_features(x)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            loss = F.ctc_loss(logp, y, [96] * 12, [15] * 12)
            loss.backward()
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            opt.step()
            torch.cuda.synchronize()
            t3 = time.perf_counter()
            if rep:
                results.append([t1-t0, t2-t1, t3-t2])
        print(json.dumps({"profile": profile, "variant": variant,
                          "seconds": [min(row[i] for row in results) for i in range(3)]}), flush=True)


if __name__ == "__main__":
    main()
