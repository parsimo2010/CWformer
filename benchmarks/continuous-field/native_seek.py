"""Check every native scoring window against a decode from the physical start of its original."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent


def compare(reference, direct):
    if len(direct) != len(reference):
        raise ValueError("Random and sequential decodes produced different durations")
    delta = np.abs(reference.astype(np.float64) - direct)
    return dict(
        frames=len(delta),
        peak=float(delta.max(initial=0)),
        above_tenth_pcm16_lsb=int((delta > 0.1 / 32768).sum()),
    )


def check(manifest, originals):
    cases = defaultdict(list)
    windows = defaultdict(list)
    for case in manifest["cases"]:
        cases[case["window"]].append(case)
    for name, window in manifest["reviewed_windows"].items():
        windows[window["path"]].append((window["start"], name, window))
    stats = {}
    for path, work in windows.items():
        with sf.SoundFile(originals / path) as sequential:
            rate = sequential.samplerate
            for start, name, window in sorted(work):
                lo = round(start * rate)
                hi = min(sequential.frames, round(window["end"] * rate))
                if sequential.tell() > lo:
                    raise ValueError("Expected disjoint prospective native windows")
                while sequential.tell() < lo:
                    sequential.read(
                        min(262144, lo - sequential.tell()),
                        dtype="float32",
                        always_2d=True,
                    )
                channel = window["channel"]
                reference = sequential.read(hi - lo, dtype="float32", always_2d=True)[
                    :, channel
                ]
                intervals = [
                    (name, lo, hi),
                    *(
                        (
                            r["id"],
                            round(r["start"] * rate),
                            min(sequential.frames, round(r["end"] * rate)),
                        )
                        for r in cases[name]
                    ),
                ]
                for ident, left, right in intervals:
                    if not lo <= left < right <= hi:
                        raise ValueError(
                            "Scored passage outside the chosen native window"
                        )
                    with sf.SoundFile(originals / path) as random:
                        random.seek(left)
                        clip = random.read(
                            right - left, dtype="float32", always_2d=True
                        )[:, channel]
                    stats[ident] = compare(reference[left - lo : right - lo], clip)
    return dict(
        windows=sum(map(len, windows.values())),
        cases=sum(map(len, cases.values())),
        checked=len(stats),
        worst_difference=max(r["peak"] for r in stats.values()),
        frames_over_tenth_lsb=sum(r["above_tenth_pcm16_lsb"] for r in stats.values()),
        exceptions={k: v for k, v in stats.items() if v["above_tenth_pcm16_lsb"]},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = {}
    for label, ref, folder in (
        (
            "replication",
            HERE.parent / "receiver-views/replication.json",
            Path("runs/receiver-views/replication/originals"),
        ),
        (
            "confirmation",
            HERE / "confirmation.json",
            Path("runs/continuous-field/originals"),
        ),
        (
            "development",
            HERE / "development.json",
            Path("runs/continuous-field/originals"),
        ),
    ):
        result[label] = check(json.loads(ref.read_bytes()), folder)
        print(
            label,
            {k: v for k, v in result[label].items() if k != "exceptions"},
            flush=True,
        )
    args.out.write_bytes((json.dumps(result, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
