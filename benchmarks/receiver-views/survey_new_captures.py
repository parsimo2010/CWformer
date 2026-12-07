"""Render receiver views within separately bounded train and validation source time."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import fft, ndimage, signal

CAPTURE = "HDSDR_20261206_231422Z_14040kHz_RF.wav"
SHA = "725c407e2a8e8a2aeac0d9b39e495eedae05077191c356bf8cac69e4638795e8"
RATE = 48000
DURATION = 45


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tune(iq, offset, width, guard):
    phase = np.arange(len(iq)) / RATE
    base = signal.sosfilt(
        signal.butter(4, width / 2, fs=RATE, output="sos"), iq * np.exp(-2j * np.pi * offset * phase)
    )
    level = 0.02
    gained = np.empty_like(base)
    for i in range(0, len(base), 480):
        section = base[i : i + 480]
        gained[i : i + 480] = section * min(128, 0.13 / max(0.00012, level))
        rms = np.sqrt(np.mean(abs(section) ** 2))
        level += (rms - level) * (1 - np.exp(-len(section) / (RATE * (0.04 if rms > level else 1.2))))
    audio = (gained * np.exp(2j * np.pi * 700 * phase)).real[guard:]
    return np.clip(audio, -1, 1), int(np.count_nonzero(abs(audio) >= 1))


def rank_envelope(env):
    score = 0.0
    units = np.geomspace(0.021, 0.16, 50)
    for first in range(0, len(env) - 397, 398):
        part = env[first : first + 398]
        low, high = np.percentile(part, [16, 82])
        if high < low * 2.4:
            continue
        mask = part > low + 0.35 * (high - low)
        edges = np.flatnonzero(np.r_[True, np.diff(mask), True])
        if len(edges) < 7:
            continue
        lengths = (np.diff(edges)[1:-1] / 200)[mask[edges[1:-2]]]
        if len(lengths) < 2:
            continue
        mismatch = np.abs(np.log2(lengths[:, None, None] / units[None, :, None] / np.array([1, 3]))).min(-1)
        fit = np.exp(-((mismatch / 0.36) ** 2)).mean(0).max()
        score += len(lengths) * fit**3 * min(2, np.log10(high / max(low, 1e-12)))
    return float(score)


def candidates(iq):
    coarse = np.lib.stride_tricks.sliding_window_view(iq, 8192)[::4096]
    power = abs(fft.fftshift(fft.fft(coarse * np.hanning(8192).astype("f")), axes=-1)) ** 2
    peak = np.percentile(10 * np.log10(power + 1e-18), 93, axis=0)
    contrast = peak - ndimage.median_filter(peak, size=111)
    bins, _ = signal.find_peaks(contrast, height=5, prominence=3, distance=5)
    freqs = fft.fftshift(fft.fftfreq(8192, 1 / RATE))[bins]
    valid = (abs(freqs) > 100) & (abs(freqs) < 23200)
    bins, freqs = bins[valid], freqs[valid]
    if not len(bins):
        return []
    short = np.lib.stride_tricks.sliding_window_view(iq, 2048)[::240]
    window = np.hanning(2048).astype("f")
    indices = np.rint(freqs * 2048 / RATE).astype(int) % 2048
    amplitudes = np.concatenate(
        [abs(fft.fft(block * window)[:, indices]) for block in np.array_split(short, 36)]
    )
    rows = []
    for i, (k, hz) in enumerate(zip(bins, freqs)):
        score = rank_envelope(amplitudes[:, i])
        if score < 5:
            continue
        margin = peak[k] - peak[bins]
        nearby = (abs(freqs - hz) >= 45) & (abs(freqs - hz) <= 220) & (margin >= 4) & (margin <= 14)
        rows.append(
            {
                "hz": round(float(hz), 4),
                "score": round(score, 5),
                "prominence_db": round(float(contrast[k]), 3),
                "neighbors": [
                    [round(float(f), 4), round(float(d), 3)] for f, d in zip(freqs[nearby], margin[nearby])
                ],
            }
        )
    return sorted(rows, key=lambda r: (-r["score"], r["hz"]))


def choose(ranked):
    selected = []
    for role in ("strong", "median", "adjacent_or_lower"):
        left = [r for r in ranked if all(abs(r["hz"] - q["hz"]) >= 400 for q in selected)]
        if not left:
            break
        if role == "strong":
            r = left[0]
        elif role == "median":
            r = left[(len(left) - 1) // 2]
        else:
            r = next((x for x in left if x["neighbors"]), left[round(0.75 * (len(left) - 1))])
        selected.append({**r, "selection": role})
    return selected


def additional_carriers(survey):
    """Visit strong remaining carriers on the training timeline without repeating a tuned band."""
    occupied = [row["hz"] for row in survey["selected"]]
    selected = []
    for candidate in survey["candidates"]:
        if all(abs(candidate["hz"] - hz) >= 550 for hz in occupied):
            selected.append({**candidate, "selection": "additional_strong"})
            occupied.append(candidate["hz"])
            if len(selected) == 2:
                break
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, default=Path.home() / "Documents/HDSDR" / CAPTURE)
    parser.add_argument("--source-sha256", default=SHA, help="Digest of a finalized native RF file")
    parser.add_argument("--split", required=True, choices=("train", "valid"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--additional-training-from", type=Path,
                        help="Original training survey whose occupied frequencies should be skipped")
    args = parser.parse_args()
    source_sha = args.source_sha256.lower()
    if sha(args.capture) != source_sha:
        raise ValueError("The selected capture differs from the reserved original")
    previous = None
    if args.additional_training_from:
        previous = json.loads(args.additional_training_from.read_bytes())
        if args.split != "train" or previous["split"] != "train" or previous["source"] != source_sha:
            raise ValueError("Additional carriers must come from the same training original")
        if args.out.resolve() == args.additional_training_from.resolve().parent:
            raise ValueError("Write additional carriers in their own directory")
    native, blind = args.out / "audio", args.out / "blind"
    clean = args.out / "narrow"
    for folder in (native, blind):
        folder.mkdir(exist_ok=True, parents=True)
    surveys, mapping = [], {}
    if args.split == "train":
        clean.mkdir(parents=True, exist_ok=True)
    with sf.SoundFile(args.capture) as source:
        if (source.samplerate, source.channels) != (RATE, 2):
            raise ValueError("Expected native 48 kHz stereo IQ")
        original_frames = source.frames
        boundary = source.frames * 3 // 4
        begin, stop = (0, boundary - 60 * RATE) if args.split == "train" else (boundary, source.frames)
        if stop - begin < RATE:
            raise ValueError("The scheduled source partition is too short")
        tiles = int(np.ceil((stop - begin) / (DURATION * RATE)))
        ends = np.linspace(begin, stop, tiles + 1).astype(int)
        if previous and (previous["source_bounds"] != [begin, stop]
                         or previous["original_frames"] != original_frames
                         or len(previous["surveys"]) != tiles):
            raise ValueError("Previous survey does not cover the registered training partition")
        for index, (left, right) in enumerate(zip(ends[:-1], ends[1:])):
            start = int(left)
            frames = int(right - left)
            guard = min(RATE, start - begin)
            source.seek(start - guard)
            z = source.read(frames + guard, dtype="float32", always_2d=True)
            iq = z[:, 0] + 1j * z[:, 1]
            if previous:
                prior = previous["surveys"][index]
                if prior["stratum"] != index or prior["start_frame"] != start:
                    raise ValueError("Training survey changed source time")
                ranked = prior["candidates"]
                chosen = additional_carriers(prior)
            else:
                ranked = candidates(iq[guard:])
                chosen = choose(ranked)
            surveys.append(
                {"stratum": index, "start_frame": start, "candidates": ranked, "selected": chosen}
            )
            for r in chosen:
                ident = hashlib.sha256(f"{source_sha}|{start}|{r['hz']:.4f}".encode()).hexdigest()[:12]
                audio, clipped = tune(iq, r["hz"], 450, guard)
                path = native / (ident + ".wav")
                sf.write(path, audio, RATE, subtype="PCM_16")
                # The blinded review wave is derived from the exact quantized source that is scored.
                pcm, sr = sf.read(path, dtype="float32")
                review = blind / path.name
                sf.write(review, signal.resample_poly(pcm, 1, 6), 8000, subtype="PCM_16")
                mapping[ident] = {
                    "source": source_sha,
                    "start_frame": start,
                    "end_frame": int(right),
                    "native_offset_hz": r["hz"],
                    "channel": 0,
                    "path": path.name,
                    "sha256": sha(path),
                    "reader_sha256": sha(review),
                    "clipped_frames": clipped,
                    "seconds": frames / RATE,
                    "selection": r["selection"],
                }
                if args.split == "train":
                    teacher, _ = tune(iq, r["hz"], 125, guard)
                    narrow = clean / (ident + ".wav")
                    sf.write(narrow, signal.resample_poly(teacher, 1, 6), 8000, subtype="PCM_16")
                    mapping[ident]["narrow_sha256"] = sha(narrow)
            print(index, len(ranked), len(chosen), flush=True)
    data = {
        "source": source_sha,
        "filename": args.capture.name,
        "sample_rate": RATE,
        "original_frames": original_frames,
        "split": args.split,
        "source_bounds": [begin, stop],
        "exclusion_frames": 60 * RATE,
        "surveys": surveys,
        "channels": mapping,
    }
    if previous:
        data["source_survey_sha256"] = sha(args.additional_training_from)
        if mapping.keys() & previous["channels"].keys():
            raise ValueError("Additional carrier duplicated an original receiver setting")
    if sha(args.capture) != source_sha:
        raise ValueError("The native recording changed while its receiver windows were being rendered")
    temporary = args.out / "survey.partial"
    temporary.write_bytes((json.dumps(data, separators=(",", ":")) + "\n").encode())
    temporary.replace(args.out / "survey.json")


if __name__ == "__main__":
    main()
