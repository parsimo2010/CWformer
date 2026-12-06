"""File, PCM stdin and live CPU inference for field-trained checkpoints."""

from __future__ import annotations

import argparse
from collections import defaultdict
import math
from pathlib import Path
import sys

import numpy as np
import soundfile as sf
import torch

from neural_decoder.field_data import StreamingResampler, decode_token, resample
from neural_decoder.train_field import load_model


class GreedyCTC:
    def __init__(self):
        self.last = 0

    def feed(self, scores):
        out = []
        for tok in scores.argmax(axis=-1):
            if tok and tok != self.last:
                out.append(int(tok))
            self.last = tok
        return out

    def flush(self):
        return []


def adjust_scores(scores, blank_bias=0.0, space_bias=0.0):
    if blank_bias or space_bias:
        scores = scores.copy()
        scores[:, 0] += blank_bias
        scores[:, 1] += space_bias
    return scores


def add_log(a, b):
    hi, lo = max(a, b), min(a, b)
    return hi if lo == -math.inf else hi + math.log1p(math.exp(lo - hi))


class PrefixCTC:
    """CWNet-style acoustic-only CTC prefix beam with bounded revision time.

    Pruning is in log space. Committed tokens never change. No callsign list or
    dictionary is consulted. The beam state is retained across audio chunks.
    """

    def __init__(self, width, max_delay_frames):
        if width < 2:
            raise ValueError("Use GreedyCTC for width 1")
        self.width = width
        self.delay = max_delay_frames
        self.neg = -math.inf
        self.beams = {(): (0.0, self.neg)}
        self.last = 0
        self.age = 0

    def feed(self, scores):
        out = []
        for frame in scores:
            k = min(len(frame), self.width + 3)
            active = set(np.argpartition(frame, -k)[-k:].tolist()) - {0}
            dest = defaultdict(lambda: [self.neg, self.neg])
            for prefix, (b, n) in self.beams.items():
                t = add_log(b, n)
                dest[prefix][0] = add_log(dest[prefix][0], t + float(frame[0]))
                end = prefix[-1] if prefix else self.last
                for tok in active | ({end} if end else set()):
                    lp = float(frame[tok])
                    extension = prefix + (tok,)
                    if end == tok:
                        if n != self.neg:
                            dest[prefix][1] = add_log(dest[prefix][1], n + lp)
                        if b != self.neg:
                            dest[extension][1] = add_log(dest[extension][1], b + lp)
                    else:
                        dest[extension][1] = add_log(dest[extension][1], t + lp)
            ordered = sorted(dest, key=lambda p: add_log(*dest[p]), reverse=True)[:self.width]
            shared = 0
            leader = ordered[0]
            while shared < len(leader) and all(len(p) > shared and p[shared] == leader[shared] for p in ordered):
                shared += 1
            if not shared and leader:
                self.age += 1
                if self.age >= self.delay:
                    shared = 1
                    ordered = [p for p in ordered if p[:1] == leader[:1]]
            elif not leader:
                self.age = 0
            if shared:
                out.extend(leader[:shared])
                self.last = leader[shared - 1]
                self.age = 0
            # Renormalize to prevent scores drifting to very large negative numbers in long streams.
            z = add_log(*dest[leader])
            self.beams = {p[shared:]: (dest[p][0] - z, dest[p][1] - z) for p in ordered}
        return out

    def flush(self):
        out = list(max(self.beams, key=lambda p: add_log(*self.beams[p])))
        self.beams = {(): (0.0, self.neg)}
        return out


class OnlineCW:
    """Stateful incremental frontend + subsampler + Conformer + CTC."""

    def __init__(self, model, chunk_ms=120, beam=1, beam_delay_ms=330, seeded_crop=False,
                 blank_bias=0.0, space_bias=0.0):
        self.model = model.eval()
        self.device = next(model.parameters()).device
        self.cfg = model.config.mel
        self.n = max(1, round(self.cfg.sample_rate * chunk_ms / 1000))
        self.state = model.init_streaming_state(self.device)
        self.stft = None
        dt_ms = 2000 * self.cfg.hop_length / self.cfg.sample_rate
        self.ctc = GreedyCTC() if beam == 1 else PrefixCTC(beam, max(1, round(beam_delay_ms / dt_ms)))
        self.blank_bias = blank_bias
        self.space_bias = space_bias
        lead = round(0.16 * self.cfg.sample_rate) if seeded_crop else 0
        self.pending = np.zeros(lead, dtype=np.float32)
        self.leading = True
        self.finished = False

    @torch.inference_mode()
    def _part(self, samples):
        wave = torch.from_numpy(np.ascontiguousarray(samples)).to(self.device).unsqueeze(0)
        features, self.stft = self.model.mel_frontend.compute_streaming(wave, self.stft)
        scores, self.state = self.model.forward_streaming(features, self.state)
        return self._tokens(self.ctc.feed(adjust_scores(scores[:, 0].cpu().numpy(), self.blank_bias, self.space_bias)))

    def _tokens(self, tokens):
        text = "".join(decode_token(x) for x in tokens)
        if self.leading:
            text = text.lstrip()
            self.leading = not bool(text)
        return text

    def feed(self, samples):
        if self.finished:
            raise RuntimeError("Decoder is already flushed")
        audio = np.concatenate((self.pending, np.asarray(samples, dtype=np.float32)))
        upto = len(audio) // self.n * self.n
        out = [self._part(audio[i:i + self.n]) for i in range(0, upto, self.n)]
        self.pending = audio[upto:].copy()
        return "".join(out)

    def flush(self, tail_sec=0.32):
        if self.finished:
            return ""
        # Give recent marks enough real silence to emit, then finish the last centered STFT window.
        response = self.feed(np.zeros(round(tail_sec * self.cfg.sample_rate), dtype=np.float32))
        tail = np.pad(self.pending, (0, self.cfg.n_fft // 2))
        self.pending = np.empty(0, dtype=np.float32)
        self.finished = True
        return response + self._part(tail) + self._tokens(self.ctc.flush())


def emit(text):
    if text:
        print(text, end="", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--wav", type=Path)
    modes.add_argument("--stdin", action="store_true", help="Read mono s16le PCM at the model's native rate")
    modes.add_argument("--device", nargs="?", const=-1, type=int, help="Capture from sounddevice (optional index)")
    p.add_argument("--channel", type=int, default=0, help="Zero-indexed channel for WAV or microphone input")
    p.add_argument("--input-rate", type=int, help="Override input sample rate for PCM stdin or live audio")
    p.add_argument("--chunk-ms", type=int, default=120)
    p.add_argument("--beam", type=int, default=1)
    p.add_argument("--blank-bias", type=float, default=0.0)
    p.add_argument("--space-bias", type=float, default=0.0)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    if min(args.chunk_ms, args.beam, args.threads) < 1 or (args.input_rate is not None and args.input_rate < 1):
        p.error("Chunk size, beam, threads and input rate must be positive")
    torch.set_num_threads(args.threads)
    model = load_model(args.checkpoint, torch.device("cpu"))
    bias = dict(blank_bias=args.blank_bias, space_bias=args.space_bias)
    decoder = OnlineCW(model, args.chunk_ms, args.beam, seeded_crop=args.wav is not None, **bias)
    sr = decoder.cfg.sample_rate
    converter = None
    try:
        if args.wav:
            audio, rate = sf.read(args.wav, dtype="float32", always_2d=True)
            if not 0 <= args.channel < audio.shape[1]:
                p.error("WAV channel index is out of range")
            audio = resample(audio[:, args.channel], rate, sr)
            for i in range(0, len(audio), decoder.n):
                emit(decoder.feed(audio[i:i + decoder.n]))
        elif args.stdin:
            rate = args.input_rate or sr
            if rate <= 0:
                p.error("Input sample rate must be positive")
            converter = StreamingResampler(rate, sr)
            n_input = max(1, round(rate * args.chunk_ms / 1000))
            while raw := sys.stdin.buffer.read(n_input * 2):
                if len(raw) % 2:
                    raise ValueError("Partial s16le PCM sample")
                emit(decoder.feed(converter.feed(np.frombuffer(raw, "<i2").astype(np.float32) / 32768)))
        else:
            import sounddevice as sd
            device = None if args.device == -1 else args.device
            capabilities = sd.query_devices(device, "input")
            rate = args.input_rate or round(capabilities["default_samplerate"])
            if rate <= 0 or not 0 <= args.channel < capabilities["max_input_channels"]:
                p.error("Check the selected device, channel and input sample rate")
            n_input = max(1, round(rate * args.chunk_ms / 1000))
            converter = StreamingResampler(rate, sr)
            with sd.InputStream(device=device, samplerate=rate, channels=args.channel + 1, dtype="float32") as stream:
                while True:
                    audio, overflowed = stream.read(n_input)
                    if overflowed:
                        print("Audio capture overflow. Decoder state reset.", file=sys.stderr)
                        decoder = OnlineCW(model, args.chunk_ms, args.beam, **bias)
                        converter = StreamingResampler(rate, sr)
                    emit(decoder.feed(converter.feed(audio[:, args.channel])))
    except KeyboardInterrupt:
        pass
    if converter is not None:
        emit(decoder.feed(converter.feed(np.empty(0, np.float32), final=True)))
    emit(decoder.flush())
    print()


if __name__ == "__main__":
    main()
