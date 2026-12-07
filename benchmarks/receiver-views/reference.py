"""Build literal keyed references from two independent readers and the original sample clock."""

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "greedy-field"))
import itertools

from reference_archive import adjudicate, level


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
    )


def confirmed_turns(a, b):
    pairs = []
    for x in a.get("confirmed_handoffs", []):
        if x.get("approximate_start") or len(x.get("incoming_keyed_symbols", [])) < 3:
            continue
        for y in b.get("observed_carrier_changes", []):
            last = y["outgoing_final_mark"]
            prefix = y["first_reviewed_characters"]
            if isinstance(prefix, list):
                if not y.get("confirmed") or not y.get("incoming_prefix_confirmed") or len(prefix) < 3:
                    continue
                prefix = "".join(k["text"] for k in prefix[:3])
            if "previous_final_mark_end_s" in x and abs(x["previous_final_mark_end_s"] - last) > 0.035:
                continue
            if (
                abs(x["first_mark_start_s"] - y["incoming_first_reviewed_mark"])
                <= 0.035
                and x["first_three"] == prefix
                and any(
                    abs(k["end"] - last) <= 0.035
                    for s in a["spans"]
                    for k in s["letters"]
                )
            ):
                pairs.append((last, x["first_mark_start_s"], x["first_three"]))
                break
    for x in a.get("handoffs", []):
        if not x.get("confirmed_for_prefix"):
            continue
        for y in b.get("handoffs", []):
            if not y.get("incoming_prefix_complete") or not y.get(
                "sender_change_confirmed"
            ):
                continue
            first = x["incoming_first_mark"]
            last = x["outgoing_final_mark"]
            if (
                abs(first - y["first_incoming_mark"]) <= 0.035
                and abs(last - y["previous_final_mark"]) <= 0.035
                and x["incoming_prefix"] == y["incoming_prefix"]
            ):
                pairs.append((last, first, x["incoming_prefix"]))
                break
    return pairs


def confirmed_quiet(a, b, rows):
    intervals = []
    for x in a.get("negative_intervals", []):
        for y in b.get("coverage", []):
            if isinstance(y, dict) and y.get("status") in (
                "no_detectable_primary_keying",
                "continuous_modulated_carrier",
            ):
                left, right = max(x["start"], y["start"]), min(x["end"], y["end"])
                if right > left:
                    intervals.append((left, right))
    for x in a.get("uncertain", []):
        if (
            x.get("reason")
            == "Persistent narrowband energy without a verifiable Morse cadence."
        ):
            for y in b.get("coverage", []):
                if (
                    isinstance(y, dict)
                    and y.get("status") == "continuous_modulated_carrier"
                ):
                    left, right = max(x["start"], y["start"]), min(x["end"], y["end"])
                    if right > left:
                        intervals.append((left, right))
    for x in a.get("negatives", []):
        for y in b.get("unkeyed_intervals", []):
            left, right = max(x["start"], y["start"]), min(x["end"], y["end"])
            if right > left:
                intervals.append((left, right))
    # Keep all disjoint dual-confirmed silence of at least one acoustic block outside keyed cases.
    for left, right in sorted(intervals):
        pos = left
        for row in sorted(rows, key=lambda r: r["start"]):
            if row["start"] >= right:
                break
            if row["end"] <= pos:
                continue
            if row["start"] - pos >= 0.12:
                yield pos, row["start"]
            pos = max(pos, row["end"])
        if right - pos >= 0.12:
            yield pos, right


def reconcile(name, a, b, audio, rate):
    spans = []
    for s in b["spans"]:
        chars = [
            c
            if c["text"] == " "
            or (c.get("confirmed", False) and s.get("role", "primary") == "primary")
            else {**c, "text": "[?]", "morse": ""}
            for c in s["characters"]
        ]
        spans.append(
            {
                **s,
                "frequency_hz": s.get("carrier_hz", s.get("frequency_hz")),
                "characters": chars,
            }
        )
    first = [
        {**s, "pitch_hz": s.get("frequency_hz", s.get("pitch_hz"))} for s in a["spans"]
    ]
    reports = {
        "a": [{**a, "spans": first}],
        "b": {
            "spans": spans,
            "coverage_notes": [b.get("coverage"), *b.get("uncertain_activity", [])],
        },
    }
    turns = confirmed_turns(a, b)
    pairs = [[left, right] for left, right, _ in turns]
    disputed = [
        [x["start"], x["end"]]
        for x in [*a.get("uncertain", []), *b.get("uncertain_activity", [])]
        if isinstance(x, dict) and "start" in x and "end" in x
    ]
    rows, ledger = adjudicate(
        {"id": name},
        reports,
        audio,
        rate,
        {
            "bridges": pairs,
            "turn_pairs": pairs,
            "handoffs": [x[1] for x in turns],
            "barriers": disputed,
        },
    )
    for row in rows:
        keys = row["characters"]
        row["handoffs"] = [
            i
            for i in row["handoffs"]
            if any(
                abs(keys[i]["start"] - inc) <= 0.04
                and "".join(k["symbol"] for k in keys[i : i + 3]) == prefix
                for _, inc, prefix in turns
            )
        ]
        for key in keys:
            evidence = next(
                (
                    s
                    for s in first
                    if s["start"] - 0.035 <= key["start"]
                    and key["end"] <= s["end"] + 0.035
                    and abs(s["pitch_hz"] - key["pitch"]) < 100
                ),
                {},
            )
            key["conditions"] = list(evidence.get("conditions", []))
            other = next(
                (
                    s
                    for s in spans
                    if s["start"] - 0.035 <= key["start"]
                    and key["end"] <= s["end"] + 0.035
                    and abs(s["frequency_hz"] - key["pitch"]) < 100
                    and s.get("role", "primary") == "primary"
                ),
                {},
            )
            key["station_mode"] = other.get("mode") or {
                "local_sidetone": "sidetone identified by reader A",
                "received_or_unassigned": "received or unassigned by reader A",
            }.get(evidence.get("role"), "unclassified")
        row["tags"] = sorted(
            set(
                row["tags"]
                + [c for k in keys for c in k["conditions"]]
                + [k["station_mode"] for k in keys]
            )
        )
    empties = list(confirmed_quiet(a, b, rows))
    for start, end in empties:
        rows.append(
            {
                "id": f"{name}-quiet-{start:.4f}",
                "source": name,
                "start": start,
                "end": end,
                "text": "",
                "characters": [],
                "handoffs": [],
                "tags": ["unkeyed receiver"],
            }
        )
    rows.sort(key=lambda r: r["start"])
    for x, y in itertools.pairwise(rows):
        if x["end"] > y["start"]:
            # Disputed acoustic material can leave overlapping half-gap padding on nearby verified groups.
            low = x["characters"][-1]["end"] if x["characters"] else x["start"]
            high = y["characters"][0]["start"] if y["characters"] else y["end"]
            split = round((max(low, y["start"]) + min(high, x["end"])) / 2, 5)
            if not low <= split <= high:
                raise ValueError(
                    f"Overlapping verified target marks {name} {low} {high}"
                )
            x["end"] = y["start"] = split
    ledger["reader_agreed_turns"] = turns
    ledger["agreed_negative_cases"] = empties
    return rows, ledger


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Prepared replication or local train/valid survey",
    )
    p.add_argument("--reader-a", type=Path)
    p.add_argument("--reader-b", type=Path)
    archive = p.add_mutually_exclusive_group()
    archive.add_argument("--contests", action="store_true", help="Adjudicate the independent club training/development events")
    archive.add_argument("--conversations", choices=("train", "development", "confirmation"),
                         help="Use the registered conversation dates and native playback hashes")
    p.add_argument(
        "--reads",
        type=Path,
        required=True,
        help="Compressed blind reads for reproduction",
    )
    p.add_argument("--out", type=Path, required=True)
    selection = p.add_mutually_exclusive_group()
    selection.add_argument(
        "--train-ids",
        type=Path,
        help="Frozen list of manually reviewed training channels",
    )
    selection.add_argument(
        "--all-training",
        action="store_true",
        help="Use the entire surveyed training partition",
    )
    args = p.parse_args()
    replication = (args.root / "map.json").exists()
    if replication:
        mapping = json.loads((args.root / "map.json").read_bytes())
        original_dir = args.root / "originals"
        if args.conversations:
            sources = [r for r in json.loads((HERE.parent / "continuous-field/sources.json").read_bytes())
                       if r["split"] == args.conversations]
            parents = {r["id"]: r for r in sources}
            if set(parents) != {w["source"] for w in mapping.values()} or any(
                parents[w["source"]]["path"] != w["path"] for w in mapping.values()
            ):
                raise ValueError("Conversation windows cross a registered date partition")
            original_dir = args.root.parent / "originals"
            for r in sources:
                if sha(original_dir / r["downloaded_path"]) != r["sha256"]:
                    raise ValueError("Original conversation bytes changed")
            files = [{"path": r["path"], "sha256": r["playback_sha256"]} for r in sources]
            corpus = "dated-conversations-" + args.conversations
        else:
            sources = json.loads((HERE / ("contest-sources.json" if args.contests else "replication-sources.json")).read_bytes())
            files = [{"path": x["id"] + ".mp3", "sha256": x["sha256"]} for x in sources]
            corpus = "club-training-and-development" if args.contests else "prospective-five-session-replication"
        for row in files:
            if sha(original_dir / row["path"]) != row["sha256"]:
                raise ValueError("Public source hash changed")
        dependencies = json.loads(
            (HERE.parent / "greedy-field" / "captures.json").read_bytes()
        )
        if any(row["sha256"] in json.dumps(dependencies) for row in files):
            raise ValueError("Replication original appears in prior source inventory")
    else:
        survey = json.loads((args.root / "survey.json").read_bytes())
        if (survey["split"] == "train") != bool(args.train_ids or args.all_training):
            raise ValueError(
                "Use the preselected training review IDs only in the training partition"
            )
        mapping = survey["channels"]
        if args.train_ids:
            mapping = {k: mapping[k] for k in json.loads(args.train_ids.read_bytes())}
        files = [{key: r[key] for key in ("path", "sha256")} for r in mapping.values()]
        corpus = survey["filename"] + "-" + survey["split"]
    if args.reader_a and args.reader_b:
        bundle = {
            k: json.loads(path.read_bytes())
            for k, path in (("a", args.reader_a), ("b", args.reader_b))
        }
        bundle["original_reader_hashes"] = [sha(args.reader_a), sha(args.reader_b)]
        args.reads.parent.mkdir(parents=True, exist_ok=True)
        args.reads.write_bytes(
            gzip.compress(json.dumps(bundle, separators=(",", ":")).encode(), mtime=0)
        )
    else:
        bundle = json.loads(gzip.decompress(args.reads.read_bytes()))
    first = {r["id"]: r for r in bundle["a"]["channels"]}
    second = bundle["b"]["files"]
    if set(first) != set(second) or set(first) != set(mapping):
        raise ValueError("Both acoustic readers must inspect every preselected channel")
    cases, audit = [], []
    for name, src in sorted(mapping.items()):
        wav = args.root / "blind" / (name + ".wav")
        if sha(wav) != (src["sha256"] if replication else src["reader_sha256"]):
            raise ValueError("Blind audio changed")
        samples, rate = sf.read(wav, dtype="float32")
        other = second[name]
        if args.conversations == "confirmation":
            # This reader records explicit last/first marks for changes at the same pitch too.
            changes = [dict(outgoing_final_mark=t["outgoing_last_mark_end"],
                            incoming_first_reviewed_mark=t["incoming_first_mark_start"],
                            first_reviewed_characters=t["incoming_symbols"], confirmed=t["confirmed"],
                            incoming_prefix_confirmed=t["prefix_confirmed"])
                       for t in other.get("handoffs", []) if "incoming_symbols" in t]
            other = {**other, "observed_carrier_changes": [*other.get("observed_carrier_changes", []), *changes]}
        rows, ledger = reconcile(name, first[name], other, samples, rate)
        if replication and not (args.contests or args.conversations):
            # The archived blind reads identify both keyed carriers. Use the same narrow
            # envelope level statistic as the original archive and preserve signed margins.
            pairs = json.loads(
                (HERE / "replication-interference.json").read_bytes()
            ).get(name, [])
            for a, b, f, g in pairs:
                target, rival = (
                    level(samples, a, b, f, rate),
                    level(samples, a, b, g, rate),
                )
                margin = float(20 * np.log10((target + 1e-9) / (rival + 1e-9)))
                ledger.setdefault("identified_interferers", []).append(
                    {
                        "start": a,
                        "end": b,
                        "target_hz": f,
                        "rival_hz": g,
                        "target_over_rival_db": round(margin, 2),
                    }
                )
                if 4 <= margin <= 14:
                    for row in rows:
                        keys = [
                            k
                            for k in row["characters"]
                            if k["end"] > a
                            and k["start"] < b
                            and abs(k["pitch"] - f) < 15
                        ]
                        if keys:
                            row["tags"] = sorted(set(row["tags"] + ["moderate QRM"]))
                            for key in keys:
                                key["conditions"] = sorted(
                                    set(key["conditions"] + ["moderate QRM"])
                                )
        offset = src["start"] if replication else 0
        for row in rows:
            row.update(
                path=src["path"],
                source=src["source"],
                channel=src.get("channel", 0),
                window=name,
            )
            for item in [row, *row["characters"]]:
                for k in ["start", "end", "a_end", "b_end"]:
                    if k in item:
                        item[k] = round(item[k] + offset, 5)
            # Polyphase conversion rounds the 8 kHz review to a whole sample. The last
            # replay sample belongs to the native recording, which can end a few frames earlier.
            native_stop = src["end"] if replication else src["seconds"]
            row["end"] = min(native_stop, row["end"])
            if any(k["end"] > row["end"] + 0.000125 for k in row["characters"]):
                raise ValueError(
                    "A keyed reference extends beyond its native recording"
                )
            cases.append(row)
        audit.append(ledger)
    value = {
        "corpus": corpus,
        "files": files,
        "cases": cases,
        "audit": audit,
        "reviewed_windows": mapping,
        "reads_sha256": sha(args.reads),
    }
    if not replication:
        sys.path.insert(0, str(HERE.parents[1]))
        from neural_decoder.source_marks import unique_source_marks

        cases, duplicates = unique_source_marks(cases, mapping, survey["sample_rate"])
        value["cases"] = cases
        if duplicates:
            value["duplicate_source_marks"] = duplicates
        value.update(
            source_bounds=survey["source_bounds"],
            survey_sha256=sha(args.root / "survey.json"),
        )
    write(args.out, value)
    print(
        len(cases),
        sum(len(r["text"]) for r in cases),
        sum(len(r["characters"]) for r in cases),
        sum(len(r["handoffs"]) for r in cases),
        sum(r["end"] - r["start"] for r in cases),
        sha(args.out),
    )


if __name__ == "__main__":
    main()
