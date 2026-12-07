"""Join independently witnessed station modes and interference to already locked acoustic marks."""

import argparse
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "greedy-field"))
from neural_decoder.rf_pairs import sha256


def write(path, value):
    path.write_bytes((json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode())


def witnesses(notes, lo, hi, pitch, *, entire=True):
    covered = [
        r
        for r in notes
        if (
            (r["start"] - 0.035 <= lo and hi <= r["end"] + 0.035)
            if entire
            else min(hi, r["end"]) - max(lo, r["start"]) >= 0.005
        )
        and r["pitch_hz"] is not None
        and abs(r["pitch_hz"] - pitch) <= 45
    ]
    if not covered:
        return []
    closest = min(abs(r["pitch_hz"] - pitch) for r in covered)
    return [
        r
        for r in covered
        if abs(r["pitch_hz"] - pitch) <= closest + 6
        and (
            r.get("rival_hz") is None
            or abs(r["pitch_hz"] - pitch) <= 0.4 * abs(r["pitch_hz"] - r["rival_hz"])
        )
    ]


def keyed_rival(row):
    if row.get("independent_rival_edges", 0) and row.get("coincident_key_down_s"):
        return True
    tags = [v.lower().replace("_", " ") for v in row.get("conditions", [])]
    return any(
        "keyed" in v
        and ("station" in v or "rival" in v or "qrm" in v or "interfer" in v)
        for v in tags
    )


def role(rows):
    modes = {r["mode"] for r in rows if r["mode"] != "unassigned"}
    return modes.pop() if len(modes) == 1 else "unassigned"


def flags(rows):
    result = set()
    for r in rows:
        for tag in r.get("conditions", []):
            text = tag.casefold()
            if "weak" in text or "low snr" in text:
                result.add("weak signal")
            if "irregular" in text or "jitter" in text:
                result.add("irregular timing")
    return result


def target_margin(audio, rate, first, last, target, rival):
    """Estimate both carriers jointly so one narrowband tone does not leak into the other."""
    delta = abs(target - rival)
    if delta < 1:
        return None
    part = audio[round(first * rate) : round(last * rate)]
    size = min(len(part), round(rate * np.clip(2.5 / delta, 0.064, 0.20)))
    if size < round(0.04 * rate):
        return None
    t = np.arange(size) / rate
    columns = [
        v
        for f in (target, rival)
        for v in (np.cos(2 * np.pi * f * t), np.sin(2 * np.pi * f * t))
    ]
    window = np.hanning(size)
    weighted = np.column_stack(columns) * window[:, None]
    if np.linalg.cond(weighted) > 8:
        return None
    frames = np.lib.stride_tricks.sliding_window_view(part, size)[
        :: max(1, round(0.0125 * rate))
    ]
    fit = (frames * window) @ np.linalg.pinv(weighted).T
    peak = np.percentile(np.hypot(fit[:, ::2], fit[:, 1::2]), 80, axis=0)
    return float(20 * np.log10((peak[0] + 1e-9) / (peak[1] + 1e-9)))


def build(root, raw, ref):
    by_window = {name: [] for name in ref["reviewed_windows"]}
    for case in ref["cases"]:
        by_window[case["window"]].append(case)
    for a in raw.values():
        if set(a["windows"]) != set(by_window):
            raise ValueError("Each reader must cover every selected window")
        for annotations in a["windows"].values():
            for r in annotations:
                if (
                    r["mode"] not in {"received", "sidetone", "unassigned"}
                    or not r["start"] < r["end"]
                    or (r["pitch_hz"] is None and r["mode"] != "unassigned")
                    or (r["pitch_hz"] is not None and r["pitch_hz"] <= 0)
                    or not r["evidence"]
                ):
                    raise ValueError(
                        "Station annotation lacks a measured span, mode or acoustic evidence"
                    )
    annotated = {}
    counts = Counter()
    for name, groups in by_window.items():
        source = ref["reviewed_windows"][name]
        path = root / "blind" / (name + ".wav")
        if sha256(path) != source["sha256"]:
            raise ValueError(
                "Condition survey WAV differs from the original blind reading"
            )
        audio, rate = sf.read(path, dtype="float32")
        for case in groups:
            keys = []
            for key in case["characters"]:
                lo, hi = [key[k] - source["start"] for k in ("start", "end")]
                pitch = key["pitch"]
                a, b = (
                    witnesses(raw[s]["windows"][name], lo, hi, pitch)
                    for s in ("a", "b")
                )
                mode = role(a) if role(a) == role(b) else "unassigned"
                localized_a, localized_b = (
                    witnesses(raw[s]["windows"][name], lo, hi, pitch, entire=False)
                    for s in ("a", "b")
                )
                tags = set()
                rivals = []
                for left in localized_a:
                    for right in localized_b:
                        if (
                            min(hi, left["end"], right["end"])
                            - max(lo, left["start"], right["start"])
                            < 0.005
                        ):
                            continue
                        tags.update(flags([left]) & flags([right]))
                        f, g = left.get("rival_hz"), right.get("rival_hz")
                        if (
                            f is None
                            or g is None
                            or not (keyed_rival(left) and keyed_rival(right))
                        ):
                            continue
                        simultaneous = left.get(
                            "coincident_key_down_s",
                            right.get("coincident_key_down_s", []),
                        )
                        if simultaneous and not any(
                            min(hi, y) > max(lo, x) for x, y in simultaneous
                        ):
                            continue
                        tolerance = min(35, 0.40 * min(abs(f - pitch), abs(g - pitch)))
                        if (
                            abs(f - g) > tolerance
                            or abs(left["pitch_hz"] - right["pitch_hz"]) > tolerance
                        ):
                            continue
                        first = max(0, left["start"], right["start"])
                        last = min(len(audio) / rate, left["end"], right["end"])
                        if last <= first:
                            continue
                        rival = (f + g) / 2
                        ratio = target_margin(audio, rate, first, last, pitch, rival)
                        if ratio is None:
                            continue
                        rivals.append(
                            dict(
                                hz=rival,
                                target_over_rival_db=round(float(ratio), 2),
                                start=first,
                                end=last,
                            )
                        )
                        if 4 <= ratio <= 14:
                            tags.add("moderate QRM")
                keys.append(
                    dict(
                        symbol=key["symbol"],
                        end=key["end"],
                        mode=mode,
                        conditions=sorted(tags),
                        rivals=rivals,
                    )
                )
                counts[mode] += 1
            annotated[case["id"]] = keys
    return annotated, counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root", type=Path, default=Path("runs/continuous-field/confirmation")
    )
    p.add_argument("--reader-a", type=Path)
    p.add_argument("--reader-b", type=Path)
    args = p.parse_args()
    archive = HERE / "condition-reads.json.gz"
    reference = HERE / "confirmation.json"
    if args.reader_a and args.reader_b:
        raw = {
            k: json.loads(path.read_bytes())
            for k, path in (("a", args.reader_a), ("b", args.reader_b))
        }
        archive.write_bytes(
            gzip.compress(json.dumps(raw, separators=(",", ":")).encode(), mtime=0)
        )
    else:
        raw = json.loads(gzip.decompress(archive.read_bytes()))
    cases, counts = build(args.root, raw, json.loads(reference.read_bytes()))
    sidecar = HERE / "confirmation-conditions.json"
    write(
        sidecar,
        dict(
            source=sha256(reference), reads=sha256(archive), counts=counts, cases=cases
        ),
    )
    contract = HERE / "receive-conditions.md"
    lock = dict(
        files={p.name: sha256(p) for p in (reference, archive, sidecar, contract)}
    )
    out = HERE / "conditions-lock.json"
    if out.exists() and json.loads(out.read_bytes()) != lock:
        raise ValueError("Previously locked conditions changed")
    write(out, lock)
    print(counts, sha256(out), flush=True)


def overlay(reference, conditions):
    if conditions["source"] != sha256(reference):
        raise ValueError("Received-mode labels use a different reference")
    value = json.loads(reference.read_bytes())
    for row in value["cases"]:
        for k, c in zip(row["characters"], conditions["cases"][row["id"]], strict=True):
            if (k["symbol"], k["end"]) != (c["symbol"], c["end"]):
                raise ValueError(
                    "Station metadata changed the literal acoustic reference"
                )
            k["station_mode"] = {
                "received": "received carrier",
                "sidetone": "local sidetone",
                "unassigned": "unassigned",
            }[c["mode"]]
            k["conditions"] = sorted(set(k["conditions"]) | set(c["conditions"]))
    return value


if __name__ == "__main__":
    main()
