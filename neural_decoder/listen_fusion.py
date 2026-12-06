"""Incremental neural copy with a rescored final transcript for each passage."""

import argparse
import base64
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import soundfile as sf
import torch

from neural_decoder.field_data import StreamingResampler
from neural_decoder.fusion import alternatives, fuse, fusion_threshold
from neural_decoder.listen_field import live_decoder
from neural_decoder.train_field import load_model


class MorseDecode:
    def __init__(self, repo):
        core = (repo / "morse_decode" / "core" / "decoder.mjs").resolve(strict=True)
        self.worker = subprocess.Popen(
            ["node", str(Path(__file__).with_name("classical_stream.mjs")), str(core)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf8",
        )

    def request(self, **fields):
        self.worker.stdin.write(json.dumps(fields) + "\n")
        self.worker.stdin.flush()
        line = self.worker.stdout.readline()
        if not line:
            raise RuntimeError("MorseDecode worker exited")
        result = json.loads(line)
        if "error" in result:
            raise RuntimeError(result["error"])
        return result["text"]

    def close(self):
        self.worker.stdin.close()
        self.worker.stdout.close()
        self.worker.wait()


class PassageDecoder:
    def __init__(self, model, classic, threshold, rate, chunk_ms=120, adaptive=False, focus_mix=0.0):
        self.model, self.classic, self.threshold = model, classic, threshold
        self.rate, self.chunk_ms = rate, chunk_ms
        self.focus_mix = focus_mix
        self.adaptive = adaptive
        self.reset()

    def reset(self):
        self.scores, self.audio = [], []
        self.convert = StreamingResampler(self.rate, self.model.config.mel.sample_rate)
        self.neural = live_decoder(
            self.model, self.chunk_ms, focus_mix=self.focus_mix, seeded_crop=True, observe=self.scores.append
        )
        self.classic.request(start=self.rate)
        self.samples, self.last_symbol = 0, 0

    def feed(self, audio):
        if self.adaptive:
            self.audio.append(audio.copy())
        self.classic.request(pcm=base64.b64encode(np.asarray(audio, "<f4").tobytes()).decode("ascii"))
        self.samples += len(audio)
        partial = self.neural.feed(self.convert.feed(audio))
        if partial.strip():
            self.last_symbol = self.samples
        return partial

    def at_boundary(self, partial):
        # Bound memory and time to finalization. Prefer completing a word during continuous sending.
        return (
            (self.last_symbol and self.samples - self.last_symbol >= 1.5 * self.rate)
            or (self.samples >= 12 * self.rate and partial.endswith(" "))
            or self.samples >= 30 * self.rate
        )

    def finish(self):
        self.neural.feed(self.convert.feed(np.empty(0, np.float32), final=True))
        self.neural.flush()
        classic = self.classic.request(finish=True)
        threshold = fusion_threshold(
            self.threshold, np.concatenate(self.audio) if self.audio else [], self.rate, self.adaptive
        )
        return fuse(alternatives(np.concatenate(self.scores), classic), threshold)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--wav", type=Path)
    modes.add_argument("--stdin", action="store_true", help="Mono s16le PCM")
    modes.add_argument("--device", type=int, const=-1, nargs="?")
    p.add_argument("--rate", type=int, default=8000, help="PCM or microphone rate")
    p.add_argument("--threshold", type=float, required=True)
    p.add_argument("--morsedecode", type=Path, default=Path.home() / "MorseDecode")
    p.add_argument("--focus-mix", type=float, default=0.0)
    p.add_argument("--adaptive", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    model = load_model(args.checkpoint, torch.device("cpu"))
    classic = MorseDecode(args.morsedecode)
    from contextlib import ExitStack

    with ExitStack() as resources:
        resources.callback(classic.close)
        rate = args.rate
        if args.wav:
            stream = resources.enter_context(sf.SoundFile(args.wav))
            rate = stream.samplerate

            def read(n):
                return stream.read(n, dtype="float32", always_2d=True)[:, 0]
        elif args.stdin:

            def read(n):
                return np.frombuffer(sys.stdin.buffer.read(2 * n), "<i2").astype(np.float32) / 32768
        else:
            import sounddevice as sd

            stream = resources.enter_context(
                sd.InputStream(
                    device=None if args.device == -1 else args.device,
                    channels=1,
                    samplerate=rate,
                    dtype="float32",
                )
            )

            def read(n):
                audio, overflow = stream.read(n)
                if overflow:
                    raise RuntimeError("Microphone overflow interrupted the passage")
                return audio[:, 0]

        decoder = PassageDecoder(
            model, classic, args.threshold, rate, adaptive=args.adaptive, focus_mix=args.focus_mix
        )
        try:
            while len(audio := read(round(rate * 0.12))):
                partial = decoder.feed(audio)
                if partial:
                    print(json.dumps({"event": "partial", "append": partial}), flush=True)
                if decoder.at_boundary(partial):
                    print(json.dumps({"event": "final", "text": decoder.finish()}), flush=True)
                    decoder.reset()
        except KeyboardInterrupt:
            pass
        if decoder.samples:
            print(json.dumps({"event": "final", "text": decoder.finish()}), flush=True)


if __name__ == "__main__":
    main()
