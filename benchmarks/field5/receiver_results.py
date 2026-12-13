"""Build a paired streaming comparison using frozen predictions, weights and reference clocks."""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from holdout_edges import OUT as TEST_RULES
from receiver_compare import (
    CASES,
    FINAL,
    MORSE_HASH,
    SCORES,
    V4,
    V4_HASH,
    material,
    verified_release,
    write,
)

from neural_decoder import verified_cw as cw
from neural_decoder.field5_data import ROOT, read
from neural_decoder.rf_pairs import sha256
from neural_decoder.select_field5 import summarize

ORDER = ("morsedecode", "v4", "candidate")
POOL = Path("benchmarks/greedy-risk/received-pool.json")
RUNNER = HERE / "receiver_compare.py"
DISPLAY = {"morsedecode": "MorseDecode", "v4": "CWformer v0.4.0", "candidate": "CWformer v0.5.0"}


def expected_digest(key):
    if key == "morsedecode":
        return MORSE_HASH
    if key == "v4":
        if sha256(V4) != V4_HASH:
            raise ValueError("Wrong earlier release")
        return V4_HASH
    return verified_release()


def official(key, name, items):
    """Use already measured unpaced copies with the same keyed passage and microphone clock."""
    short = {"published-20m": "20m", "rf-holdout": "rf"}.get(name, name)
    lock_name = "published_20m" if short == "20m" else short
    base = FINAL.parent if key == "candidate" else V4.parent
    lock_path = base / "frozen" / (lock_name + "-lock.json")
    lock = read(lock_path)
    code = expected_digest(key)
    if (
        lock["manifest"] != sha256(items[0])
        or lock["checkpoint"] != code
        or (lock["chunk_ms"], lock["threads"], lock["interop_threads"], lock["beam"])
        != (120, 2, 1, 1)
    ):
        raise ValueError("Off-air replay differs from frozen settings")
    stem = base / "archival-regression" if short == "archive" else base
    report = stem / (short + "-unpaced.json")
    data = read(report)
    if data["lock"] != sha256(lock_path) or data["paced"]:
        raise ValueError("Mismatched replay metrics")
    rows = items[1]
    source = report.with_suffix(".jsonl")
    refs = {k: v for k, v, _, _ in cw.entries(rows)}
    preds = {}
    with source.open("rb") as f:
        for row in map(json.loads, f):
            k = row["id"]
            if k in preds or refs.get(k) != row["expected"]:
                raise ValueError("Changed display reference or duplicate replay")
            preds[k] = row["observed"]
    row = cw.session_metrics(rows, preds)
    if set(preds) != set(refs) or any(row[k] != data["all"][k] for k in ("edits", "characters")):
        raise ValueError("Cannot verify the published total")
    details = dict(
        code=code,
        observed_sha256=sha256(source),
        metrics_sha256=sha256(report),
        lock=sha256(lock_path),
        clock_seconds=data["all"]["seconds"],
        origin="unpaced",
    )
    return preds, details


def cached(key, suite, name, items):
    source = SCORES / key / (name + ".json")
    data = read(source)
    refs = cw.identity((k, v) for k, v, _, _ in cw.entries(items[1]))
    code = expected_digest(key)
    expected = dict(
        decoder=key,
        weights=code,
        suite=suite,
        cohort=name,
        reference=refs,
        manifest=sha256(items[0]),
        block_ms=120,
        method=sha256(RUNNER),
    )
    if data["metadata"] != expected:
        raise ValueError("Stale streaming predictions " + str(source))
    pred = data["predictions"]
    if set(pred) != {k for k, _, _, _ in cw.entries(items[1])}:
        raise ValueError("Incomplete receiver predictions")
    details = dict(
        code=code,
        observed_sha256=sha256(source),
        pcm_sha256=data["pcm"],
        frames=data["frames"],
        clock_seconds=data["seconds"],
        origin="incremental",
    )
    return pred, details


def subset(sets, rules, preds):
    pool = read(POOL)
    for name, stamp in pool["inputs"].items():
        if sha256(Path("benchmarks") / name) != stamp:
            raise ValueError("Changed received-only inputs")
    source = {
        (name, c["id"]): c for name in ("replication", "confirmation") for c in sets[name][1]
    }
    answers = {key: {} for key in preds}
    rule = dict(edges={}, excluded={})
    rows = []
    for entry in pool["cases"]:
        n, k = entry["corpus"], entry["id"]
        c = source.pop((n, k))
        if entry["source"] != c["source"] or len(cw.normalize(c["text"])) != entry["characters"]:
            raise ValueError("Received-only reference changed")
        rows.append(c)
        for key, data in preds.items():
            answers[key][k] = data[n][k]
        for t in ("edges", "excluded"):
            if k in rules[n][t]:
                rule[t][k] = rules[n][t][k]
    if len(rows) != 165 or sum(len(cw.normalize(c["text"])) for c in rows) != 942:
        raise ValueError("Wrong received-only sample")
    rule["references"] = cw.identity((k, t) for k, t, _, _ in cw.entries(rows))
    return (POOL, rows, Path(".")), rule, answers


def compare(name, items, answers, rule, receipts):
    result = {}
    for key, preds in answers.items():
        amended, strict, changes = cw.paired(name, items, preds, rule, summarize)
        result[key] = dict(verified=amended, strict=strict, changes=changes)
    if receipts:
        recordings = {
            (r["pcm_sha256"], r["frames"])
            for r in receipts.values()
            if r["origin"] == "incremental"
        }
        clocks = [r["clock_seconds"] for r in receipts.values()]
        if len(recordings) != 1 or max(clocks) - min(clocks) > 0.00001:
            raise ValueError(f"Receivers saw different audio for {name} {clocks}")
    return dict(
        results=result,
        inputs=receipts,
        supported=sum(len(s) for s in rule["edges"].values()),
        excluded=rule["excluded"],
        reference=rule["references"],
        manifest=sha256(items[0]),
    )


def study(suite, keys=ORDER):
    sets = material(suite)
    path = cw.EVIDENCE if suite == "development" else TEST_RULES
    rules = cw.rules(path)
    if set(sets) != set(rules) or suite == "test" and set(sets) != set(CASES):
        raise ValueError("Missing scoring rules")
    results = {}
    raw = {key: {} for key in keys}
    for name, items in sets.items():
        if rules[name]["manifest"] != sha256(items[0]):
            raise ValueError("Reference file no longer matches scoring")
        pred = {}
        receipts = {}
        for key in keys:
            if suite == "test" and (key == "candidate" or key == "v4" and name != "rf-holdout"):
                pred[key], receipts[key] = official(key, name, items)
            else:
                pred[key], receipts[key] = cached(key, suite, name, items)
            raw[key][name] = pred[key]
        results[name] = compare(name, items, pred, rules[name], receipts)
    if suite == "test":
        items, rule, answers = subset(sets, rules, raw)
        results["received-only"] = compare("received-only", items, answers, rule, {})
    for name, v in results.items():
        print(
            name,
            *(
                f"{k} {m['strict']['edits']} -> {m['verified']['edits']}/{m['verified']['characters']}"
                for k, m in v["results"].items()
            ),
            flush=True,
        )
    return dict(suite=suite, rules=sha256(path), groups=results)


def table(reports):
    body = [
        "# Receiver comparison on streaming audio",
        "",
        "Every receiver hears the same sample range of each case with a fresh start. Input advances in 120 ms blocks. The neural receivers use a single network with greedy CTC. The classic receiver uses its default JavaScript decoder.",
        "",
        "Each cell shows verified-CW micro-CER followed by the number of display edits. Lower is better. The last column shows original edits in the same receiver order, retaining quiet examples and every insertion. The case column counts eligible passages over all passages. The evidence column counts supported crop edges. Raw-clock timing is reported separately.",
        "",
    ]
    for result in reports:
        body.extend(
            [
                "## " + result["suite"].title(),
                "",
                "| Set | Cases | Characters | Supported edges | MorseDecode | CWformer v0.4.0 | CWformer v0.5.0 | Original edits |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for n, r in result["groups"].items():
            row = [r["results"][k] for k in ORDER]
            v = row[0]["verified"]
            left = f"| {n} | {v['clips']}/{row[0]['strict']['clips']} | {v['characters']} | {r['supported']} | "
            values = " | ".join(
                f"{m['verified']['cer']:.2%} ({m['verified']['edits']})" for m in row
            )
            orig = " / ".join(str(m["strict"]["edits"]) for m in row)
            body.append(left + values + " | " + orig + " |")
        body.append("")
    body.extend(
        [
            "The received-only set is a subset of replication and confirmation. Natural validation, the 36 dB attenuation check and the two derived stress groups overlap. The reserved tails reuse some stations heard on the two earlier development recordings. Do not add rows to estimate independent coverage.",
            "",
            "The 20 m result is a historical regression. The three fresh RF sources are the prospectively reserved test. Development scores from these streaming runs can differ from batched training selection scores. Only verified passages enter the revised CER. The paired JSON includes every exclusion and applied waiver.",
            "",
        ]
    )
    return "\n".join(body)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--check-classic",
        action="store_true",
        help="Validate the development control during training",
    )
    a = p.parse_args()
    if a.check_classic:
        study("development", ["morsedecode"])
    else:
        reports = [study("development"), study("test")]
        write(
            ROOT / "final/receiver-results.json",
            dict(script=sha256(Path(__file__)), reports=reports),
        )
        (ROOT / "final/receiver-results.md").write_text(
            table(reports), encoding="utf8", newline="\n"
        )
