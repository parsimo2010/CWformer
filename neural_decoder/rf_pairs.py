"""Render fresh receiver views of the same keyed transmission from original train or development RF."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from neural_decoder.field_data import catalog, encode_reference, read_clip

BASE_RATE = 2000
AUDIO_RATE = 8000


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def envelope(base, rate):
    sos = signal.butter(3, 38, fs=rate, output="sos")
    return np.abs(signal.sosfiltfilt(sos, base))


class Original:
    def __init__(self, path, channel):
        self.rate = channel.get("capture_sample_rate") or channel["capture_rate_hz"]
        self.file = None
        self.raw = None
        if path.suffix.lower() == ".raw":
            self.raw = np.memmap(path, dtype="<c8", mode="r")
            self.frames = len(self.raw)
        else:
            self.file = sf.SoundFile(path)
            if self.file.samplerate != self.rate:
                raise ValueError(f"Capture sample-rate mismatch: {path}")
            self.frames = self.file.frames
        self.iq = path.name.startswith("HDSDR_") or channel.get("capture_mode") == "iq"

    def close(self):
        if self.file is not None:
            self.file.close()

    def channel(self, start_seconds, frames, offset_hz):
        """Keep the original noise and adjacent stations in a two-kilohertz channel."""
        start = round(start_seconds * self.rate)
        stop = start + round(frames * self.rate / AUDIO_RATE)
        if not 0 <= start < stop <= self.frames + 1:
            raise ValueError("Reviewed interval lies outside the native recording")
        divisor = math.gcd(BASE_RATE, self.rate)
        down = self.rate // divisor
        first = max(0, start - round(0.075 * self.rate)) // down * down
        last = min(self.frames, stop + round(0.075 * self.rate))
        if self.raw is not None:
            samples = self.raw[first:last]
        else:
            self.file.seek(first)
            channels = self.file.read(last - first, dtype="float32", always_2d=True)
            samples = channels[:, 0]
            if self.iq:
                samples = samples + 1j * channels[:, 1]
        rotation = np.exp(-2j * np.pi * offset_hz / self.rate * np.arange(len(samples))).astype("complex64")
        centered = signal.resample_poly(samples * rotation, BASE_RATE // divisor, down)
        begin = round((start - first) * BASE_RATE / self.rate)
        return centered[begin : begin + math.ceil(frames * BASE_RATE / AUDIO_RATE)]


def make_cache(catalog_path, recordings, output, split, max_rate):
    if split not in {"train", "valid"}:
        raise ValueError("RF view generation is restricted to training and development sessions")
    clips, meta = catalog(catalog_path)
    selected = {c.id: c for c in clips if c.split == split and c.rate == AUDIO_RATE}
    groups = defaultdict(list)
    for recording in json.loads(catalog_path.read_bytes())["recordings"]:
        ch = recording.get("channel", {})
        hz = ch.get("capture_sample_rate") or ch.get("capture_rate_hz")
        if not hz or hz > max_rate or "capture_file" not in ch:
            continue
        offset = ch.get("offset_hz")
        if ch.get("rf_hz") is not None and ch.get("capture_center_hz") is not None:
            offset = ch["rf_hz"] - ch["capture_center_hz"]
        if offset is None:
            continue
        for row in recording["clips"]:
            if row["id"] in selected:
                c = selected[row["id"]]
                groups[(ch["capture_file"], c.capture)].append((ch, c, offset))
    output.mkdir(parents=True, exist_ok=True)
    temporary = output / "baseband.c64.partial"
    if (output / "index.json").exists():
        raise FileExistsError(f"Choose a new RF cache directory: {output}")
    result = {
        "catalog": meta["sha256"],
        "split": split,
        "rate": BASE_RATE,
        "sources": {},
        "clips": {},
        "excluded": {},
    }
    with temporary.open("wb") as sink:
        for (name, digest), rows in sorted(groups.items()):
            path = recordings / name
            if not path.exists():
                result["excluded"][name] = "original unavailable"
                continue
            if sha256(path) != digest:
                raise ValueError(f"Original capture hash mismatch: {name}")
            result["sources"][digest] = name
            original = Original(path, rows[0][0])
            try:
                for ch, c, offset in sorted(
                    rows, key=lambda row: row[1].render_start_seconds + row[1].start / AUDIO_RATE
                ):
                    start = c.render_start_seconds + c.start / AUDIO_RATE
                    base = original.channel(start, c.frames, offset)
                    clean = read_clip(catalog_path.parent, c)
                    pitch = ch.get("tone_hz", 700)
                    local = signal.resample_poly(
                        clean * np.exp(-2j * np.pi * pitch / AUDIO_RATE * np.arange(len(clean))), 1, 4
                    )
                    if min(len(base), len(local)) < BASE_RATE // 8 or len(base) != len(local):
                        result["excluded"][c.id] = "unsupported duration or source boundary"
                        continue
                    a, b = envelope(base, BASE_RATE), envelope(local, BASE_RATE)
                    corr = float(np.corrcoef(a, b)[0, 1])
                    if not np.isfinite(corr) or corr < 0.65:
                        result["excluded"][c.id] = {
                            "envelope_correlation": round(corr, 4) if np.isfinite(corr) else None
                        }
                        continue
                    gain = 2 * np.linalg.norm(b) / max(1e-10, np.linalg.norm(a))
                    position = sink.tell() // 8
                    sink.write((base * gain).astype("<c8").tobytes())
                    result["clips"][c.id] = {
                        "position": position,
                        "count": len(base),
                        "original": digest,
                        "source_seconds": start,
                        "rf_offset_hz": offset,
                        "frames": c.frames,
                        "pcm_sha256": c.sha,
                        "pitch_hz": pitch,
                        "envelope_correlation": round(corr, 5),
                    }
            finally:
                original.close()
            print(name, len(rows), len(result["clips"]), flush=True)
    if not result["clips"]:
        raise ValueError("No aligned source RF windows found")
    final = output / "baseband.c64"
    temporary.replace(final)
    result["baseband_sha256"] = sha256(final)
    temporary_index = output / "index.partial"
    temporary_index.write_bytes((json.dumps(result, separators=(",", ":")) + "\n").encode())
    temporary_index.replace(output / "index.json")


def filtered(base, width, offset=0.0):
    # Receiver IF magnitude, with reflection at the two crop edges.
    guard = min(len(base) - 1, 140)
    padded = np.pad(base, (guard, guard), mode="reflect")
    bins = np.fft.fftfreq(len(padded), 1 / BASE_RATE)
    response = 1 / np.sqrt(1 + (np.abs(bins - offset) / (width / 2)) ** 8)
    return np.fft.ifft(np.fft.fft(padded) * response)[guard : guard + len(base)]


def audible(base, pitch, frames):
    up = signal.resample_poly(base.astype("complex64"), 4, 1)[:frames]
    osc = np.exp(2j * np.pi * pitch * np.arange(len(up)) / AUDIO_RATE)
    return (up * osc).real.astype("float32")


class ReceiverViews:
    def __init__(self, directory, clips, meta, split="train", extended=True):
        index = json.loads((directory / "index.json").read_bytes())
        path = directory / "baseband.c64"
        if (
            index["catalog"] != meta["sha256"]
            or index["split"] != split
            or sha256(path) != index["baseband_sha256"]
        ):
            raise ValueError("RF cache identity or partition mismatch")
        parents = {c.id: c for c in clips if c.split == split}
        self.meta = index["clips"]
        self.clips = []
        for name, row in self.meta.items():
            c = parents.get(name)
            if not c or (row["original"], row["pcm_sha256"], row["frames"]) != (c.capture, c.sha, c.frames):
                raise ValueError("RF view has an invalid source capture or crop")
            self.clips.append(c)
        self.base = np.memmap(path, mode="r", dtype="<c8")
        self.durations = np.array([c.frames / AUDIO_RATE for c in self.clips])
        self.captures = np.array([c.capture for c in self.clips])
        self.extended = extended

    def choose(self, rng, seconds, exclude=None):
        allowed = self.durations <= seconds
        if exclude is not None:
            allowed &= self.captures != exclude
        indices = np.flatnonzero(allowed)
        if not len(indices):
            return None
        # Balance original sessions halfway between per-crop and per-capture sampling.
        if rng.random() < 0.5:
            capture = rng.choice(np.unique(self.captures[indices]))
            indices = indices[self.captures[indices] == capture]
        return self.clips[rng.choice(indices)]

    def native(self, clip):
        row = self.meta[clip.id]
        return self.base[row["position"] : row["position"] + row["count"]]

    def pair(self, clip, rng, regime=None, pitch_shift=0, details=None):
        base = self.native(clip)
        nominal = self.meta[clip.id]["pitch_hz"]
        pitch = rng.uniform(320, 1300) if rng.random() < 0.67 else nominal
        width = rng.uniform(170, 740)
        offset = rng.uniform(-0.29, 0.29) * width
        clean = audible(filtered(base, 112), nominal, clip.frames)
        received = filtered(base, width, offset)
        regime = regime or rng.choice(["native", "noise", "adjacent", "fading"], p=[0.22, 0.30, 0.27, 0.21])
        if details is not None:
            details.update(
                pitch_hz=float(pitch + pitch_shift),
                width_hz=float(width),
                offset_hz=float(offset),
                rival=None,
            )
        if regime in ("adjacent", "noise"):
            if regime == "noise":
                # The off-tone shoulder comes from the same native RF samples.
                side = rng.choice([-1, 1]) * rng.uniform(505, 740)
                other = filtered(base, rng.uniform(160, 320), side)
                shift = -side + rng.uniform(-35, 35)
                ratio = rng.uniform(-2, 9)
            else:
                candidates = np.flatnonzero(self.captures != clip.capture)
                if not len(candidates):
                    wanted_hz = self.meta[clip.id]["rf_offset_hz"]
                    candidates = [
                        i
                        for i, c in enumerate(self.clips)
                        if abs(self.meta[c.id]["rf_offset_hz"] - wanted_hz) > 500
                    ]
                    if not len(candidates):
                        raise ValueError("No distinct received carrier for the adjacent-station case")
                rival = self.clips[rng.choice(candidates)]
                if details is not None:
                    details["rival"] = rival.id
                other = filtered(self.native(rival), rng.uniform(90, 165))
                shift = rng.choice([-1, 1]) * rng.uniform(48, 208)
                ratio = rng.uniform(5, 14)
            n = min(len(received), len(other))
            i = rng.integers(len(received) - n + 1)
            j = rng.integers(len(other) - n + 1)
            piece = other[j : j + n] * np.exp(2j * np.pi * shift * np.arange(n) / BASE_RATE)
            wanted_rms = np.sqrt(np.mean(abs(filtered(base, 110)) ** 2))
            other_rms = max(1e-7, np.sqrt(np.mean(abs(piece) ** 2)))
            received[i : i + n] += piece * (wanted_rms / other_rms) * 10 ** (-ratio / 20)
        elif regime == "fading":
            # Vary the coherent carrier against the receiver noise actually present.
            t = np.arange(len(base)) / BASE_RATE
            strength = (
                1
                - rng.uniform(0.30, 0.92)
                * (0.5 + 0.5 * np.cos(2 * np.pi * rng.uniform(0.16, 1.2) * t + rng.uniform(0, 6.28))) ** 2
            )
            received += (strength - 1) * filtered(base, 82)
        elif regime != "native":
            raise ValueError(f"Unknown RF regime: {regime}")
        noisy = audible(received, pitch + pitch_shift, clip.frames)
        gain = rng.uniform(0.65, 1.35)
        noisy *= min(gain, 0.97 / max(0.00001, np.abs(noisy).max()))
        clean /= max(1, np.abs(clean).max())
        return noisy, clean

    def example(self, seed, front, duration, return_clean, wide_rate=0):
        rng = np.random.default_rng(seed)
        limit = duration - 0.49
        joined = rng.random() < 0.23
        first = self.choose(rng, limit * (0.49 if joined else 1))
        if first is None:
            first = self.choose(rng, limit)
        if first is None:
            raise ValueError("A complete RF training utterance does not fit the frame budget")

        def receiver_shift():
            return int(rng.choice([1000, 2000])) if wide_rate and rng.random() < wide_rate else 0

        signal_view, clean = self.pair(first, rng, pitch_shift=receiver_shift())
        text = first.text
        if joined:
            gap = round(rng.uniform(0.30, 0.90) * AUDIO_RATE)
            second = self.choose(rng, limit - (len(signal_view) + gap) / AUDIO_RATE, exclude=first.capture)
            if second is not None:
                noisy2, clean2 = self.pair(second, rng, pitch_shift=receiver_shift())
                # Fill the turn gap with receiver floor from the original capture.
                shoulder = filtered(self.native(first), 210, 640)
                floor = audible(shoulder, 160, first.frames)
                if len(floor) < gap:
                    floor = np.resize(floor, gap)
                floor = floor[:gap]
                floor *= min(1.0, 0.11 * np.std(signal_view) / max(1e-6, np.std(floor)))
                signal_view = np.concatenate([signal_view, floor, noisy2])
                clean = np.concatenate([clean, np.zeros(gap, np.float32), clean2])
                text += " " + second.text
        row = (front(signal_view, AUDIO_RATE), encode_reference(text, extended=self.extended), text)
        return (*row, clean) if return_clean else row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "valid"], required=True)
    parser.add_argument("--max-rate", type=int, default=625000)
    args = parser.parse_args()
    make_cache(args.catalog, args.recordings, args.out, args.split, args.max_rate)


if __name__ == "__main__":
    main()
