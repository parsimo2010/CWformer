"""Training background from the exact channels used for independent copy."""

import argparse
import hashlib
import json
import wave
from pathlib import Path

import numpy as np
from filelock import FileLock

from neural_decoder.continuous_training import RATE, STRIDE, Interval, acoustic_example
from neural_decoder.field5_data import ROOT, SurveyAudio, records, sources
from neural_decoder.field_data import catalog
from neural_decoder.rf_pairs import sha256

BEFORE = 4 * RATE
AFTER = 14 * STRIDE


def layout(survey):
    """Derive each cut on the original train-only receiver clock."""
    needed = {clip.id: i for i, (_, clip, _) in enumerate(survey.rows)}
    registry = sources()
    plan = [None] * len(survey.rows)
    for folder in dict.fromkeys(folder for folder, _, _ in survey.rows):
        for c, ch in records(folder, registry):
            i = needed.pop(c.id, None)
            if i is None:
                continue
            _, registered, label = survey.rows[i]
            if c != registered or c.split != "train" or c.rate != RATE:
                raise ValueError("Unregistered context")
            keyed = label[1:-1]
            if (
                not keyed
                or label[0] != 1
                or label[-1] != 1
                or len(keyed) + sum(a == b for a, b in zip(keyed, keyed[1:]))
                > (c.frames + STRIDE - 1) // STRIDE
            ):
                raise ValueError("Survey target does not fit its acoustic interval")
            start, end = ch["bounds_48k"]
            frames = (end - start) // 6
            prefix = min(c.start // STRIDE * STRIDE, BEFORE)
            suffix = min(frames - c.end, AFTER)
            plan[i] = (ch["survey"], ch["review_id"], frames, prefix, suffix)
    if needed:
        raise ValueError("Incomplete training contexts")
    return plan


def identity(plan):
    return hashlib.sha256(json.dumps(plan, separators=(",", ":")).encode()).hexdigest()


def open_window(pack, ident, frames, roots):
    label = Path() if pack == "primary" else Path(pack)
    if len(ident) != 64 or not all(i in "0123456789abcdef" for i in ident):
        raise ValueError("Invalid channel ID")
    if label.is_absolute() or len(label.parts) > 1 or ".." in label.parts:
        raise ValueError("Invalid review folder")
    paths = [p / label / "blind" / "audio" / (ident + ".wav") for p in roots]
    src = next((p for p in paths if p.is_file()), None)
    if src is None:
        raise FileNotFoundError(str(paths))
    with wave.open(str(src), "rb") as f:
        if (f.getnframes(), f.getframerate(), f.getnchannels(), f.getsampwidth()) != (
            frames,
            RATE,
            1,
            2,
        ):
            raise ValueError("Wrong receiver sampling clock")
        buf = f.readframes(frames)
    if len(buf) != 2 * frames or hashlib.sha256(b"8000/2/" + buf).hexdigest() != ident:
        raise ValueError("The full blind waveform changed")
    return buf


def build(survey, roots, out):
    """Store the raw shoulders only. Each center is already in the train-only bank."""
    from collections import defaultdict

    out.mkdir(exist_ok=True, parents=True)
    with FileLock(str(out / "write.lock"), timeout=0):
        if (out / "index.json").is_file():
            ContextBank(out, survey)
            return
        plan = layout(survey)
        grouped = defaultdict(list)
        offsets = [0]
        for i, (pack, ref, frames, left, right) in enumerate(plan):
            grouped[pack, ref, frames].append(i)
            offsets.append(offsets[-1] + left + right)
        tmp = out / "context.partial"
        with tmp.open("wb") as f:
            f.truncate(offsets[-1] * 2)
            for number, (key, entries) in enumerate(grouped.items(), 1):
                buf = open_window(*key, roots)
                for i in entries:
                    c = survey.rows[i][1]
                    a, b = c.start * 2, c.end * 2
                    if hashlib.sha256(buf[a:b]).hexdigest() != c.sha:
                        raise ValueError("Context differs from the accepted PCM")
                    left, right = plan[i][-2:]
                    extra = buf[a - 2 * left : a] + buf[b : b + 2 * right]
                    if len(extra) != (left + right) * 2:
                        raise ValueError("Truncated receiver context")
                    f.seek(offsets[i] * 2)
                    f.write(extra)
                if number % 2000 == 0:
                    print(number, len(grouped), flush=True)
        tmp.replace(out / "context.s16")
        meta = dict(
            windows=len(grouped),
            clips=len(plan),
            samples=offsets[-1],
            before=BEFORE,
            after=AFTER,
            mapping=identity(plan),
            identity=survey.identity,
            rate=RATE,
            sha256=sha256(out / "context.s16"),
        )
        data = out / "index.partial"
        data.write_bytes((json.dumps(meta, indent=2, sort_keys=True) + "\n").encode())
        data.replace(out / "index.json")
        print(meta, flush=True)


class ContextBank:
    def __init__(self, out, survey):
        meta = json.loads((out / "index.json").read_bytes())
        plan = layout(survey)
        self.survey = survey
        self.prefix = [v[-2] for v in plan]
        self.offsets = np.cumsum([0] + [v[-2] + v[-1] for v in plan], dtype=np.int64)
        path = out / "context.s16"
        if (
            meta["rate"] != RATE
            or meta["identity"] != survey.identity
            or meta["clips"] != len(plan)
            or (meta["before"], meta["after"]) != (BEFORE, AFTER)
            or meta["mapping"] != identity(plan)
            or meta["samples"] != int(self.offsets[-1])
            or path.stat().st_size != 2 * meta["samples"]
            or meta["sha256"] != sha256(path)
        ):
            raise ValueError("Unregistered receiver context or bank")
        self.hash = meta["sha256"]
        self.data = np.memmap(path, dtype="<i2", mode="r")

    def draw(self, i, front, rng, usage, *, history=True):
        folder, c, label = self.survey.rows[i]
        if c.split != "train" or label[0] != 1 or label[-1] != 1:
            raise ValueError("Unexpected survey target")
        a, b = self.offsets[i : i + 2]
        before = self.prefix[i]
        prefix = min(before, int(rng.integers(25, BEFORE // STRIDE + 1)) * STRIDE)
        center = self.survey.bank.read(i, c)
        signal = np.empty(len(center) + (b - a), dtype="f")
        signal[:before] = self.data[a : a + before] / np.float32(32768)
        signal[before : before + len(center)] = center
        signal[before + len(center) :] = self.data[a + before : b] / np.float32(32768)
        if not history:
            signal[:before] = 0
            signal[before + len(center) :] = 0
        part = Interval(folder, c.capture, before, before + c.frames, tuple(label[1:-1]), ())
        usage["history_examples"] += 1
        usage["history_samples"] += prefix if history else 0
        usage["history_source:" + c.capture] += 1
        usage["history_keyed"] += sum(t != 1 for t in label)
        return acoustic_example(part, front, prefix, signal)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--roots", nargs="+", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--withhold", required=True, type=Path)
    p.add_argument("--catalog", type=Path, default=ROOT / "dec06" / "corpus.json")
    p.add_argument("--surveys", type=Path, nargs="+", required=True)
    args = p.parse_args()
    clips, _ = catalog(args.catalog)
    survey = SurveyAudio(
        args.surveys,
        586132,
        (c.sha for c in clips if c.split in {"train", "valid"}),
        withhold=args.withhold,
    )
    build(survey, args.roots, args.out)


if __name__ == "__main__":
    main()
