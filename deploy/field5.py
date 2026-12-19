"""Streaming field v5 inference with ONNX Runtime CPU. No PyTorch dependency."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import onnxruntime as ort
import soundfile as sf

from neural_decoder.resampler import StreamingResampler


class Model:
    def __init__(self, path, threads=1):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        config = json.loads((path.parent / "receiver.json").read_bytes())
        self.tokens = config["tokens"]
        self.initial = {}
        with (path.parent / "initial.bin").open("rb") as f:
            for name, shape in config["state"].items():
                self.initial[name] = np.fromfile(f, "<f4", np.prod(shape)).reshape(shape)
        self.outputs = ["scores", *("next_" + k for k in self.initial)]


class Stream:
    def __init__(self, model, rate):
        self.model = model
        self.state = model.initial
        self.converter = StreamingResampler(rate, 8000)
        # 160 ms quiet minus 12 already seeded hops, plus half the centered FFT.
        self.buffer = np.zeros(576, np.float32)
        self.last = 0
        self.leading = True
        self.finished = False

    def feed(self, samples, final=False, observe=None):
        if self.finished:
            raise RuntimeError("Stream already ended")
        self.finished = final
        audio = np.concatenate((self.buffer, self.converter.feed(samples, final=final)))
        if final:
            audio = np.pad(audio, (0, 2560 + 256))  # 320 ms quiet + centered FFT
        result = []
        while len(audio) >= (512 if final else 1392):
            count = min(6, (len(audio) - 512) // 160 + 1)
            window = audio[:1392] if len(audio) >= 1392 else np.pad(audio, (0, 1392-len(audio)))
            scores, *values = self.model.session.run(self.model.outputs, dict(audio=window, **self.state))
            self.state = dict(zip(self.state, values))
            if observe:
                observe(scores[:count])
            for token in scores[:count].argmax(-1):
                if token and token != self.last:
                    text = self.model.tokens[token]
                    if not self.leading or text.strip():
                        result.append(text)
                        self.leading = False
                self.last = token
            audio = audio[960:]
        self.buffer = audio.copy()
        return "".join(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--threads", type=int, default=1)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--wav", type=Path)
    source.add_argument("--stdin-rate", type=int, help="Mono signed 16-bit little-endian PCM")
    parser.add_argument("--paced", action="store_true", help="Pace a file at input speed")
    args = parser.parse_args()
    model = Model(args.model, args.threads)
    wav = sf.SoundFile(args.wav) if args.wav else None
    rate = wav.samplerate if wav else args.stdin_rate
    stream = Stream(model, rate)
    n = round(rate * .12)
    frames = 0
    start = time.perf_counter()
    work = []
    while True:
        if wav:
            data = wav.read(n, dtype="float32", always_2d=True)[:, 0]
        else:
            data = np.frombuffer(sys.stdin.buffer.read(n * 2), "<i2").astype(np.float32) / 32768
        frames += len(data)
        if wav and args.paced:
            time.sleep(max(0, start + frames/rate - time.perf_counter()))
        before = time.perf_counter()
        print(stream.feed(data, final=not len(data)), end="", flush=True)
        work.append(time.perf_counter() - before)
        if not len(data):
            break
    if wav:
        wav.close()
    print()
    if frames:
        print(f"{frames/rate:.1f}s, compute RTF {sum(work)*rate/frames:.3f}, "
              f"p95 work {1000*np.percentile(work, 95):.1f} ms", file=sys.stderr)


if __name__ == "__main__":
    main()
