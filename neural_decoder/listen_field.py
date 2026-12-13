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

from neural_decoder.field_data import StreamingResampler, decode_token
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
    """CTC prefix beam with bounded revision time and an optional character prior.

    Pruning is in log space. Committed tokens never change. No callsign list or
    dictionary is consulted. The beam state is retained across audio chunks.
    """

    def __init__(self, width, max_delay_frames, prior=None, prior_weight=0.):
        if width < 2:
            raise ValueError("Use GreedyCTC for width 1")
        self.prior, self.prior_weight = prior, prior_weight
        self.history = ()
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
                bias = self.prior((self.history + prefix)[-8:]) if self.prior else None
                for tok in active | ({end} if end else set()):
                    lp = float(frame[tok])
                    extension = prefix + (tok,)
                    acoustic_lm = lp if bias is None else lp + self.prior_weight * float(bias[tok])
                    if end == tok:
                        if n != self.neg:
                            dest[prefix][1] = add_log(dest[prefix][1], n + lp)
                        if b != self.neg:
                            dest[extension][1] = add_log(dest[extension][1], b + acoustic_lm)
                    else:
                        dest[extension][1] = add_log(dest[extension][1], t + acoustic_lm)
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
                self.history = (self.history + leader[:shared])[-8:]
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
                 blank_bias=0.0, space_bias=0.0, observe=None, prior=None, prior_weight=0.):
        self.observe = observe
        self.model = model.eval()
        self.device = next(model.parameters()).device
        self.cfg = model.config.mel
        self.n = max(1, round(self.cfg.sample_rate * chunk_ms / 1000))
        self.state = model.init_streaming_state(self.device)
        self.stft = None
        dt_ms = 2000 * self.cfg.hop_length / self.cfg.sample_rate
        self.ctc = GreedyCTC() if beam == 1 else PrefixCTC(beam, max(1, round(beam_delay_ms / dt_ms)), prior, prior_weight)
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
        return self._emit_scores(scores)

    def _emit_scores(self, scores):
        values = scores[:, 0].cpu().numpy()
        if self.observe is not None and len(values):
            self.observe(values)
        return self._tokens(self.ctc.feed(adjust_scores(values, self.blank_bias, self.space_bias)))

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

    @torch.inference_mode()
    def flush(self, tail_sec=0.32):
        if self.finished:
            return ""
        # Give recent marks enough real silence to emit, then finish the last centered STFT window.
        response = self.feed(np.zeros(round(tail_sec * self.cfg.sample_rate), dtype=np.float32))
        tail = np.pad(self.pending, (0, self.cfg.n_fft // 2))
        self.pending = np.empty(0, dtype=np.float32)
        self.finished = True
        response += self._part(tail)
        if (getattr(self.model, "future_context", None) is not None
                or getattr(self.model, "mark_context", None) is not None):
            last = self.model.finish_future_context(self.state)
            if last is not None:
                response += self._emit_scores(last)
        return response + self._tokens(self.ctc.flush())


def live_decoder(model, chunk_ms, beam=1, *, focus_mix=0., seeded_crop=False, observe=None,
                 blank_bias=0., space_bias=0., prior=None, prior_weight=0.):
    if focus_mix:
        if not 0 < focus_mix <= 1 or chunk_ms != 120 or blank_bias or space_bias or prior:
            raise ValueError("The calibrated tracking mode uses 120 ms blocks and unmodified logits")
        from neural_decoder.tracking_filter import OnlineViews
        return OnlineViews(model, focus_mix, beam, seeded_crop, observe)
    return OnlineCW(model, chunk_ms, beam, seeded_crop=seeded_crop, observe=observe,
                    blank_bias=blank_bias, space_bias=space_bias, prior=prior, prior_weight=prior_weight)


def emit(text):
    if text:
        print(text, end="", flush=True)


def decoding_options(model, beam=None, text_prior=None, prior_weight=None):
    """Resolve explicit CLI options and the validation-selected release settings."""
    from neural_decoder.text_prior import load_prior, prior_from_state
    defaults = getattr(model, "decoder_defaults", {})
    beam = beam if beam is not None else (5 if text_prior else defaults.get("beam", 1))
    if beam < 1:
        raise ValueError("Beam width must be positive")
    prior = None
    if beam > 1:
        if text_prior:
            prior = load_prior(text_prior)
        elif getattr(model, "prior_state", None) is not None:
            prior = prior_from_state(model.prior_state)
    weight = prior_weight if prior_weight is not None else defaults.get("prior_weight", .35)
    return dict(beam=beam, prior=prior, prior_weight=weight if prior else 0.)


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
    p.add_argument("--beam", type=int, help="Override the checkpoint beam width (1 for greedy)")
    p.add_argument("--blank-bias", type=float, default=0.0)
    p.add_argument("--space-bias", type=float, default=0.0)
    p.add_argument("--text-prior", type=Path)
    p.add_argument("--prior-weight", type=float)
    p.add_argument("--focus-mix", type=float, default=0.)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    if min(args.chunk_ms, args.threads, args.beam or 1) < 1 or args.beam == 0 or (args.input_rate is not None and args.input_rate < 1):
        p.error("Chunk size, beam, threads and input rate must be positive")
    torch.set_num_threads(args.threads)
    model = load_model(args.checkpoint, torch.device("cpu"))
    bias = dict(focus_mix=args.focus_mix, blank_bias=args.blank_bias, space_bias=args.space_bias)
    bias.update(decoding_options(model, args.beam, args.text_prior, args.prior_weight))
    decoder = live_decoder(model, args.chunk_ms, seeded_crop=args.wav is not None, **bias)
    sr = decoder.cfg.sample_rate
    converter = None
    try:
        if args.wav:
            with sf.SoundFile(args.wav) as source:
                if not 0 <= args.channel < source.channels:
                    p.error("WAV channel index is out of range")
                converter = StreamingResampler(source.samplerate, sr)
                n_input = max(1, round(source.samplerate * args.chunk_ms / 1000))
                for block in source.blocks(n_input, dtype="float32", always_2d=True):
                    emit(decoder.feed(converter.feed(block[:, args.channel])))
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
                        decoder = live_decoder(model, args.chunk_ms, **bias)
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
