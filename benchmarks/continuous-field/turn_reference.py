"""Measure complete handoff prefixes even when a neighboring unscored word gap breaks a CER passage."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def b_turns(channel):
    for t in channel.get("observed_carrier_changes", []):
        if (
            t.get("confirmed")
            and t.get("incoming_prefix_confirmed")
            and t.get("outgoing_suffix_confirmed")
        ):
            yield (
                t["outgoing_final_mark"],
                t["incoming_first_reviewed_mark"],
                t["outgoing_carrier_hz"],
                t["incoming_carrier_hz"],
                t["first_reviewed_characters"],
            )
    for t in channel.get("handoffs", []):
        if (
            t.get("confirmed")
            and t.get("prefix_confirmed")
            and t.get("incoming_symbols")
        ):
            yield (
                t["outgoing_last_mark_end"],
                t["incoming_first_mark_start"],
                t["outgoing_carrier_hz"],
                t["incoming_carrier_hz"],
                t["incoming_symbols"],
            )


def match(a, b, offset):
    if len(a) < 3 or len(b) < 3:
        return []
    keys = []
    for x, y in zip(a[:3], b[:3], strict=True):
        if (
            not x.get("character")
            or not y.get("confirmed")
            or x["character"] != y["text"]
            or x["pattern"] != y["morse"]
        ):
            return []
        if abs(x["start"] - y["start"]) > 0.035 or abs(x["end"] - y["end"]) > 0.035:
            return []
        if len(x["marks"]) != len(y["marks"]) or len(x["marks"]) != len(x["pattern"]):
            return []
        if any(
            abs(m["start"] - q[0]) > 0.045 or abs(m["end"] - q[1]) > 0.045
            for m, q in zip(x["marks"], y["marks"])
        ):
            return []
        keys.append(
            dict(
                symbol=x["character"],
                code=x["pattern"],
                start=round(offset + (x["start"] + y["start"]) / 2, 5),
                end=round(offset + (x["end"] + y["end"]) / 2, 5),
                a_end=round(offset + x["end"], 5),
                b_end=round(offset + y["end"], 5),
            )
        )
    return keys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--split", choices=("train", "development", "confirmation"), required=True
    )
    args = p.parse_args()
    ref = HERE / (args.split + ".json")
    data = json.loads(ref.read_bytes())
    readings = HERE / (args.split + "-reads.json.gz")
    payload = readings.read_bytes()
    if hashlib.sha256(payload).hexdigest() != data["reads_sha256"]:
        raise ValueError("Blind reference bundle changed")
    raw = json.loads(gzip.decompress(payload))
    events = []
    for ac in raw["a"]["channels"]:
        name = ac["id"]
        w = data["reviewed_windows"][name]
        offset = w["start"]
        other = list(b_turns(raw["b"]["files"][name]))
        seen = set()
        for a in ac.get("confirmed_handoffs", []):
            if a.get("approximate_start") or not a.get("previous_final_mark"):
                continue
            for i, (last, first, old_hz, new_hz, bs) in enumerate(other):
                if (
                    i in seen
                    or abs(a["previous_final_mark"]["end"] - last) > 0.035
                    or abs(a["first_mark_start_s"] - first) > 0.035
                ):
                    continue
                if (
                    abs(a["outgoing_frequency_hz"] - old_hz) > 40
                    or abs(a["incoming_frequency_hz"] - new_hz) > 40
                ):
                    continue
                keys = match(a["incoming_keyed_symbols"], bs, offset)
                if not keys:
                    continue
                seen.add(i)
                events.append(
                    dict(
                        window=name,
                        source=w["source"],
                        previous_end=round(
                            offset + (a["previous_final_mark"]["end"] + last) / 2, 5
                        ),
                        incoming_start=round(
                            offset + (a["first_mark_start_s"] + first) / 2, 5
                        ),
                        outgoing_hz=round((a["outgoing_frequency_hz"] + old_hz) / 2, 2),
                        incoming_hz=round((a["incoming_frequency_hz"] + new_hz) / 2, 2),
                        characters=keys,
                    )
                )
                break
    result = dict(
        manifest=hashlib.sha256(ref.read_bytes()).hexdigest(),
        reads=data["reads_sha256"],
        events=events,
    )
    out = HERE / (args.split + "-whole-window-turns.json")
    out.write_bytes((json.dumps(result, indent=2) + "\n").encode())
    print(args.split, len(events), "independent complete-window prefixes", flush=True)


if __name__ == "__main__":
    main()
