"""Make a blind local review pack with measured context around conflicting gaps."""

import argparse
import hashlib
import json
import wave
from collections import defaultdict
from pathlib import Path

from copy_recall import HERE, ROOT, earlier, lines, load, match, observations, stamp


def conflicts(group, parts, withhold):
    earlier_keys = list(earlier(group))
    allowed = {k.source for _, k, _, _ in earlier_keys}
    idx = defaultdict(list)
    discard = {r["id"] for r in load(withhold)["clips"]}
    for j in observations([ROOT / n for n in parts], discard, allowed):
        idx[j.source, j.stream, int(j.first)].append(j)
    for _, k, _, prev in earlier_keys:
        j = match(k, idx)
        if j is None:
            continue
        if k.code != j.code:
            yield "pulse", k, j, (max(k.first, j.first) + min(k.stop, j.stop)) / 2
        elif prev:
            a = match(prev, idx)
            if (
                a
                and a.code == prev.code
                and j.group == a.group
                and j.offset == a.offset + 1
                and j.space != k.space
            ):
                yield "gap", k, j, (a.stop + j.first) / 2


def locate(parts, targets):
    found = {}
    for part in parts:
        for row in lines(ROOT / part / "catalog.jsonl.gz"):
            for c in row["clips"]:
                if c["id"] in targets:
                    ch = row["channel"]
                    if ch["split"] != "train" or c["id"] in found:
                        raise ValueError("Bad assignment")
                    found[c["id"]] = ch
    if set(found) != targets:
        raise ValueError("Missing review context")
    return found


def pack(group, parts, withhold, work, out):
    tasks = list(conflicts(group, parts, withhold))
    channels = locate(parts, {j.group for _, _, j, _ in tasks})
    meta = []
    dest = out / "audio"
    dest.mkdir(exist_ok=True, parents=True)
    for kind, k, j, center in tasks:
        ch = channels[j.group]
        pack = ch["survey"]
        src = work if pack == "primary" else work / pack
        original = ch["review_id"]
        with wave.open(str(src / "blind/audio" / (original + ".wav")), "rb") as f:
            if (f.getframerate(), f.getsampwidth(), f.getnchannels()) != (8000, 2, 1):
                raise ValueError("Changed format")
            wave_bytes = f.readframes(f.getnframes())

        def digest(raw):
            return hashlib.sha256(b"8000/2/" + raw).hexdigest()

        if digest(wave_bytes) != original:
            raise ValueError("Changed channel")
        sample = round(8000 * (center - ch["bounds_48k"][0] / 48000))
        if not 1000 <= sample <= len(wave_bytes) // 2 - 1000:
            raise ValueError("Insufficient adjacent evidence")
        radius = min(4 * 8000, sample, len(wave_bytes) // 2 - sample)
        audio = wave_bytes[2 * (sample - radius) : 2 * (sample + radius)]
        name = digest(audio)
        with wave.open(str(dest / (name + ".wav")), "wb") as wav:
            wav.setparams((1, 2, 8000, len(audio) // 2, "NONE", ""))
            wav.writeframes(audio)
        meta.append(
            dict(
                id=name,
                kind=kind,
                earlier=vars(k),
                second=vars(j),
                view=original,
                center=sample,
                radius=radius,
            )
        )
    if len(set(m["id"] for m in meta)) != len(meta):
        raise ValueError("Repeated cut")
    raw = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode()
    definition = dict(
        withhold=stamp(withhold),
        parts={p: stamp(ROOT / p / "lock.json") for p in parts},
        sha256=hashlib.sha256(raw).hexdigest(),
        count=len(meta),
    )
    (out / "key.json").write_bytes(raw)
    (out / "lock.json").write_bytes((json.dumps(definition, indent=2) + "\n").encode())
    print(definition, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=("external", "hdsdr"))
    p.add_argument("work", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("parts", nargs="+")
    p.add_argument("--withhold", type=Path, default=HERE / "withhold-extra.json")
    a = p.parse_args()
    pack(a.group, a.parts, a.withhold, a.work, a.out)
