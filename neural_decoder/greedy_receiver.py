"""Single-network greedy receiver. Both file replay and live PCM use this pipeline."""

import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from neural_decoder.acoustic_ensemble import AcousticEnsemble
from neural_decoder.field_data import StreamingResampler
from neural_decoder.listen_field import OnlineCW
from neural_decoder.train_field import load_model

CHUNK_MS = 120
THREADS = 2


def acoustic_model(checkpoint):
    torch.set_num_threads(THREADS)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    model = load_model(checkpoint, torch.device("cpu"))
    if isinstance(model, AcousticEnsemble):
        raise TypeError("Greedy field deployment requires a single acoustic network")
    if {parameter.dtype for parameter in model.parameters()} != {torch.float32}:
        raise ValueError("Greedy field deployment uses FP32 parameters")
    return model


@dataclass
class Replay:
    events: list = field(default_factory=list)
    block_seconds: list = field(default_factory=list)
    frames: int = 0
    seconds: float = 0.0
    elapsed: float = 0.0
    setup_seconds: float = 0.0


def receive(model, read, rate, sink, *, paced=False, record=False, origin=None):
    """Read mono blocks, emit permanent text and optionally record actual delivery times."""
    if rate <= 0:
        raise ValueError("Input sample rate must be positive")
    origin = time.perf_counter() if origin is None else origin
    initial_ms = getattr(model, "decoder_defaults", {}).get("startup_silence_ms", 0)
    if initial_ms not in (0, 160):
        raise ValueError("Unrecognized frozen receiver startup")
    decoder = OnlineCW(model, CHUNK_MS, beam=1, seeded_crop=initial_ms == 160)
    converter = StreamingResampler(rate, decoder.cfg.sample_rate)
    block_size = max(1, round(rate * CHUNK_MS / 1000))
    replay = Replay()

    def deliver(fragment, eof):
        if fragment:
            sink.write(fragment)
            sink.flush()
            if record:
                replay.events.append(
                    {
                        "text": fragment,
                        "wall_s": time.perf_counter() - origin,
                        "received_frames": replay.frames,
                        "eof": eof,
                    }
                )

    replay.setup_seconds = time.perf_counter() - origin
    while True:
        start = time.perf_counter()
        block = read(block_size)
        if not len(block):
            break
        replay.frames += len(block)
        if paced:
            deadline = origin + replay.frames / rate
            while (remaining := deadline - time.perf_counter()) > 0:
                time.sleep(remaining)
        deliver(decoder.feed(converter.feed(block)), False)
        if record:
            replay.block_seconds.append(time.perf_counter() - start)
    deliver(decoder.feed(converter.feed(np.empty(0, np.float32), final=True)) + decoder.flush(), True)
    replay.elapsed = time.perf_counter() - origin
    replay.seconds = replay.frames / rate
    return replay


def receive_file(model, path, sink, *, start=0.0, end=None, channel=0, paced=False, record=False):
    origin = time.perf_counter()
    with sf.SoundFile(path) as source:
        if not 0 <= channel < source.channels:
            raise ValueError("Selected input channel is out of range")
        first = round(start * source.samplerate)
        stop = source.frames if end is None else round(end * source.samplerate)
        if not 0 <= first < stop <= source.frames:
            raise ValueError(f"Invalid replay bounds in {path}: {first}..{stop} of {source.frames}")
        source.seek(first)

        def read(size):
            return source.read(min(size, stop - source.tell()), dtype="float32", always_2d=True)[:, channel]

        replay = receive(model, read, source.samplerate, sink, paced=paced, record=record, origin=origin)
    replay.elapsed = time.perf_counter() - origin
    return replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--wav", type=Path, help="Receiver audio readable by libsndfile")
    source.add_argument("--stdin-rate", type=int, help="Read mono signed 16-bit little-endian PCM")
    source.add_argument(
        "--device", nargs="?", const=-1, type=int, help="Capture from the default or indexed input device"
    )
    parser.add_argument("--channel", type=int, default=0)
    args = parser.parse_args()
    model = acoustic_model(args.checkpoint)
    if args.wav:
        receive_file(model, args.wav, sys.stdout, channel=args.channel)
    elif args.device is not None:
        import sounddevice as sd

        device = None if args.device == -1 else args.device
        info = sd.query_devices(device, "input")
        if not 0 <= args.channel < info["max_input_channels"]:
            parser.error("Selected capture channel is out of range")
        rate = round(info["default_samplerate"])
        with sd.InputStream(
            device=device, samplerate=rate, channels=args.channel + 1, dtype="float32"
        ) as stream:

            def read_device(size):
                try:
                    block, overflowed = stream.read(size)
                except KeyboardInterrupt:
                    return np.empty(0, np.float32)
                if overflowed:
                    raise OSError("Input capture overflowed and lost audio")
                return block[:, args.channel]

            receive(model, read_device, rate, sys.stdout)
    else:
        if args.channel != 0:
            parser.error("PCM stdin is mono")

        def read(size):
            raw = sys.stdin.buffer.read(size * 2)
            if len(raw) % 2:
                raise ValueError("Partial PCM sample at EOF")
            return np.frombuffer(raw, "<i2").astype(np.float32) / 32768

        receive(model, read, args.stdin_rate, sys.stdout)
    print()


if __name__ == "__main__":
    main()
