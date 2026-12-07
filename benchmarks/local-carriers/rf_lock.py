"""Bind original RF, fixed receiver channels and all three independent reads to their literal cases."""

import json
import sys
from collections import Counter
from pathlib import Path

import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from neural_decoder.field_replay import native_end, symbols
from neural_decoder.rf_pairs import sha256


def verify():
    root = Path("runs/local-carriers/rf-holdout")
    manifest = json.loads((HERE / "rf-reference.json").read_bytes())
    expected = json.loads((HERE / "rf-sessions.json").read_bytes())
    windows = json.loads((HERE / "rf-map.json").read_bytes())
    original = {
        r["id"]: sha256(root / "originals" / (r["id"] + ".wav")) for r in expected
    }
    prior = [
        HERE.parent / "greedy-field/captures.json",
        HERE.parent / "continuous-field/sources.json",
        HERE.parent / "receiver-views/contest-sources.json",
        HERE.parent / "receiver-views/replication-sources.json",
    ]
    if (
        len(set(original.values())) != 3
        or original != manifest["sources"]
        or any(
            d in p.read_text(encoding="utf8") for p in prior for d in original.values()
        )
    ):
        raise ValueError(
            "Observing stations must be independent of all previous sessions"
        )
    if windows != manifest["reviewed_windows"] or set(original) != {
        w["source"] for w in windows.values()
    }:
        raise ValueError("Incomplete RF survey")
    bounds = {}
    for r in manifest["files"]:
        wav = root / "audio" / r["path"]
        if sha256(wav) != r["sha256"]:
            raise ValueError("Differing native demodulation")
        bounds[r["path"]] = sf.info(wav)
    if len(bounds) != len(windows) or manifest["reads_sha256"] != sha256(
        HERE / "rf-reads.json.gz"
    ):
        raise ValueError("Missing acoustic evidence")
    counts = {name: Counter() for name in original}
    seen = set()
    for r in manifest["cases"]:
        native_end(r, bounds[r["path"]])
        if r["id"] in seen or symbols(r["text"]) != [
            k["symbol"] for k in r["characters"]
        ]:
            raise ValueError("Invalid keyed reference")
        seen.add(r["id"])
        w = windows[r["window"]]
        if (
            w["source"] != r["source"]
            or w["original_sha256"] != original[r["source"]]
            or r["path"] != w["path"]
            or not w["start"] <= r["start"] < r["end"] <= w["end"]
        ):
            raise ValueError(
                "Passage does not belong to the registered original or receiver"
            )
        previous_end = r["start"] - 0.001
        for k in r["characters"]:
            if not previous_end - 0.015 <= k["start"] < k["end"] <= r["end"] + 0.001:
                raise ValueError("Verified marks must be ordered on the native clock")
            previous_end = k["end"]
        counts[r["source"]].update(
            cases=1,
            display=len(r["text"]),
            keyed=len(r["characters"]),
            handoffs=len(r["handoffs"]),
            seconds=r["end"] - r["start"],
        )
    for event in manifest["whole_window_turns"]:
        counts[event["source"]]["whole_window_prefixes"] += 1
    if any(not c["keyed"] for c in counts.values()):
        raise ValueError("Every reserved observing station must contribute reviewed CW")
    result = dict(
        files={
            name: sha256(HERE / name)
            for name in (
                "rf-reference.json",
                "rf-sessions.json",
                "rf-map.json",
                "rf-survey.json",
                "rf-reads.json.gz",
                "rf-protocol.md",
            )
        },
        sources=original,
        counts=counts,
        prior_manifests={p.name: sha256(p) for p in prior},
    )
    return result


def main():
    result = verify()
    target = HERE / "rf-reference-lock.json"
    if target.exists() and json.loads(target.read_bytes()) != result:
        raise ValueError("A different RF field manifest is already locked")
    target.write_bytes((json.dumps(result, indent=2) + "\n").encode())
    print(json.dumps(result["counts"]), sha256(target))


if __name__ == "__main__":
    main()
