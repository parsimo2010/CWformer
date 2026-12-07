"""Blind native 20 m regression clips and compare independent readings at physical mark edges."""

import argparse
from collections import Counter
from functools import lru_cache
import gzip
import hashlib
import json
import re
import shutil
from pathlib import Path

import soundfile as sf
import numpy as np

from reference import reconcile, sha


def prepare(manifest, audio, root):
    folder = root / "blind"
    folder.mkdir(parents=True, exist_ok=True)
    files = {r["path"]: r["sha256"] for r in manifest["files"]}
    mapping = {}
    for row in manifest["cases"]:
        path = audio / row["path"]
        digest = files[row["path"]]
        info = sf.info(path)
        if sha(path) != digest or (info.samplerate, info.channels, info.subtype) != (
            8000,
            1,
            "PCM_16",
        ):
            raise ValueError(f"Expected the published native PCM for {row['id']}")
        name = hashlib.sha256(
            ("historical-edge-audit-v1|" + digest).encode()
        ).hexdigest()[:12]
        if name in mapping:
            raise ValueError("Duplicate native recording")
        shutil.copyfile(path, folder / (name + ".wav"))
        mapping[name] = {"id": row["id"], "sha256": digest}
    (root / "map.json").write_bytes((json.dumps(mapping, indent=2) + "\n").encode())
    print(len(mapping), "blinded native clips")


def match_ends(old, new):
    """Monotone maximum-cardinality matching within 35 ms, then minimum total timing error."""

    @lru_cache(maxsize=None)
    def visit(i, j):
        if i == len(old) or j == len(new):
            return 0, 0, ()
        options = [visit(i + 1, j), visit(i, j + 1)]
        delta = abs(old[i]["end"] - new[j]["end"])
        if delta <= 0.035:
            count, cost, pairs = visit(i + 1, j + 1)
            options.append((count + 1, cost - round(1e6 * delta), ((i, j), *pairs)))
        return max(options, key=lambda option: option[:2])

    return visit(0, 0)[2]


def spaces(text):
    tokens = re.findall(r"<[A-Z]+>|.", text)
    return [
        i + 1 < len(tokens) and tokens[i + 1] == " "
        for i, token in enumerate(tokens)
        if token != " "
    ]


def review(manifest, args):
    mapping = json.loads((args.root / "map.json").read_bytes())
    if args.reader_a and args.reader_b:
        bundle = {
            k: json.loads(p.read_bytes())
            for k, p in (("a", args.reader_a), ("b", args.reader_b))
        }
        bundle["original_reader_hashes"] = [sha(args.reader_a), sha(args.reader_b)]
        args.reads.write_bytes(
            gzip.compress(json.dumps(bundle, separators=(",", ":")).encode(), mtime=0)
        )
    else:
        bundle = json.loads(gzip.decompress(args.reads.read_bytes()))
    first = {r["id"]: r for r in bundle["a"]["channels"]}
    second = bundle["b"]["files"]
    if set(first) != set(second) or set(first) != set(mapping) or len(first) != 1174:
        raise ValueError(
            "Both independent reads must cover the complete published corpus"
        )
    by_id = {r["id"]: r for r in manifest["cases"]}
    totals, latencies, reports = Counter(), [], []
    for name, src in sorted(mapping.items()):
        native = args.root / "blind" / (name + ".wav")
        if sha(native) != src["sha256"]:
            raise ValueError("Blinded PCM differs from the legacy source")
        samples, rate = sf.read(native, dtype="float32")
        rows, audit = reconcile(name, first[name], second[name], samples, rate)
        prev = by_id[src["id"]]
        old = prev["characters"]
        following = spaces(prev["text"])
        new = []
        for row in rows:
            for key, word in zip(row["characters"], spaces(row["text"]), strict=True):
                new.append({**key, "word_after": word, "passage": row["id"]})
        pairs = match_ends(old, new)
        counts = Counter(
            files=1,
            legacy_keyed=len(old),
            two_reader_keyed=len(new),
            matched_ends=len(pairs),
        )
        disagreements = []
        for i, j in pairs:
            delta = round(1000 * (new[j]["end"] - old[i]["end"]), 4)
            latencies.append(delta)
            if old[i]["symbol"] == new[j]["symbol"]:
                counts["same_keyed_symbol"] += 1
            else:
                disagreements.append(
                    {
                        "index": i,
                        "legacy": old[i],
                        "independent": new[j],
                        "change_ms": delta,
                    }
                )
        for (i, j), (k, l) in zip(pairs, pairs[1:]):
            if k == i + 1 and l == j + 1 and new[j]["passage"] == new[l]["passage"]:
                counts["comparable_boundaries"] += 1
                counts["same_space_decision"] += int(
                    following[i] == new[j]["word_after"]
                )
                counts["space_only_in_legacy"] += int(
                    following[i] and not new[j]["word_after"]
                )
                counts["space_only_in_reread"] += int(
                    not following[i] and new[j]["word_after"]
                )
        totals.update(counts)
        reports.append(
            {
                "id": src["id"],
                "anonymous_id": name,
                "counts": counts,
                "disagreements": disagreements,
                "verified": rows,
                "coverage": audit,
            }
        )
    if totals["legacy_keyed"] != 7004:
        raise ValueError("Historical keyed denominator changed")
    summary = {
        "manifest": sha(args.manifest),
        "reads": sha(args.reads),
        "all": totals,
        "absolute_edge_difference_ms_p50_p95": (
            np.percentile(np.abs(latencies), [50, 95]).tolist() if latencies else []
        ),
    }
    (args.root / "results.json").write_bytes(
        (json.dumps(summary, indent=2) + "\n").encode()
    )
    (args.root / "audit.json.gz").write_bytes(
        gzip.compress(json.dumps(reports, separators=(",", ":")).encode(), mtime=0)
    )
    print(json.dumps(summary), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=Path("runs/strict-field/20m.json"))
    p.add_argument("--audio", type=Path, default=Path("data/morsedecode-cw"))
    p.add_argument(
        "--root", type=Path, default=Path("runs/strict-field/historical-edge-audit")
    )
    p.add_argument("--reader-a", type=Path)
    p.add_argument("--reader-b", type=Path)
    p.add_argument(
        "--reads", type=Path, help="Reconcile or reproduce the two-reader audit"
    )
    args = p.parse_args()
    manifest = json.loads(args.manifest.read_bytes())
    if args.reads:
        review(manifest, args)
    else:
        prepare(manifest, args.audio, args.root)


if __name__ == "__main__":
    main()
