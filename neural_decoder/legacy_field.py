"""Reproduce the three legacy ONNX decoder baselines on the frozen validation captures."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import onnxruntime as ort
import torch

from neural_decoder.field_data import catalog
from neural_decoder.field_eval import score


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("morseneural", "cwnet", "cwformer"))
    p.add_argument("--code", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--catalog", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--inject-noise", type=float, default=0.0, help="MorseNeural's optional receiver-audio preset")
    a = p.parse_args()
    clips, _ = catalog(a.catalog)
    validation = [c for c in clips if c.split == "valid"]
    torch.set_num_threads(a.threads)
    session = ort.InferenceSession

    def local_session(*args, **kwargs):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = a.threads
        opts.inter_op_num_threads = 1
        return session(*args, sess_options=opts, **kwargs)

    ort.InferenceSession = local_session
    # Use each repo's own top-level config/vocab in a fresh process.
    sys.modules.pop("vocab", None)
    sys.modules.pop("config", None)
    sys.path.insert(0, str(a.code.resolve()))
    model = str(a.model.resolve())
    if a.kind == "morseneural":
        module = importlib.import_module("infer_onnx")
        decoder = module.OnnxDecoder(model, inject_noise=a.inject_noise)
        decoder._rng = np.random.default_rng(1206)
        predict = lambda path: decoder.decode_file(path)
    elif a.kind == "cwnet":
        module = importlib.import_module("inference_onnx")
        decoder = module.CWFormerONNX(model)
        predict = lambda path: decoder.decode_file(path)
    else:
        module = importlib.import_module("inference_onnx")
        decoder = module.CWFormerStreamingONNX(model)
        predict = lambda path: decoder.decode_audio(module.load_audio(path, decoder.sample_rate))
    begin = time.perf_counter()
    guesses = {c.id: predict(str(a.catalog.parent / "audio" / f"{c.id}.wav")) for c in validation}
    a.output.write_text(json.dumps({"system": a.kind, "model": str(a.model), "split": "valid", "inject_noise": a.inject_noise,
                                    "wall_seconds": time.perf_counter()-begin, "score": score(validation, guesses)},
                                   indent=2) + "\n", encoding="utf-8")
    a.output.with_suffix(".jsonl").write_text("".join(json.dumps({"id": k, "text": v}) + "\n"
                                                      for k, v in guesses.items()), encoding="utf-8")


if __name__ == "__main__":
    main()
