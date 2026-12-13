"""Reconcile rankings and every per-set edit change without running a decoder."""

import argparse
import csv
from pathlib import Path

from neural_decoder.field5_data import BENCH, ROOT, read
from neural_decoder.select_field5 import key, scoring_lock
from neural_decoder.verified_cw import rules


def summary(base, prefix):
    cohorts = rules()
    rows = [read(p) for p in (base / "development").glob("*/verified.json")]
    if not rows or any(r["scoring"] != scoring_lock() for r in rows):
        raise ValueError("Missing or obsolete rescoring")
    ordered = sorted(rows, key=key)
    previous = sorted(rows, key=lambda r: key(r | r["strict"]))
    old = {r["sha256"]: i for i, r in enumerate(previous, 1)}
    names = {r["sha256"]: f"{Path(r['path']).parent.name}/{r['step']}" for r in rows}
    baseline = next(r for r in rows if r["incumbent"])
    winner = ordered[0]
    with prefix.with_suffix(".csv").open("w", newline="", encoding="utf8") as f:
        table = csv.writer(f, lineterminator="\n")
        table.writerow(
            [
                "trial",
                "sha256",
                "strict_rank",
                "cw_rank",
                "strict_objective",
                "cw_objective",
                "cohort",
                "clips",
                "eligible",
                "strict_characters",
                "cw_characters",
                "strict_edits",
                "cw_edits",
                "strict_cer",
                "cw_cer",
                "excluded_edits",
                "edge_edits",
                "edge_tokens",
                "excluded_nonempty",
                "excluded_output",
            ]
        )
        for rank, r in enumerate(ordered, 1):
            for k, x in r["development"].items():
                y = r["strict"]["development"][k]
                t = r["changes"][k]["counts"]
                if y["edits"] - x["edits"] != t.get("excluded_edits", 0) + t.get("edge_edits", 0):
                    raise ValueError("Unexplained change")
                table.writerow(
                    [
                        names[r["sha256"]],
                        r["sha256"],
                        old[r["sha256"]],
                        rank,
                        r["strict"]["objective"],
                        r["objective"],
                        k,
                        y["clips"],
                        x["clips"],
                        y["characters"],
                        x["characters"],
                        y["edits"],
                        x["edits"],
                        y["cer"],
                        x["cer"],
                        t.get("excluded_edits", 0),
                        t.get("edge_edits", 0),
                        t.get("waived_tokens", 0),
                        t.get("excluded_nonempty", 0),
                        t.get("excluded_output", 0),
                    ]
                )
    lines = [
        "# Development scoring comparison",
        "",
        f"The [CW-only amendment](scoring.md) was applied to all {len(rows)} candidate checkpoints in this comparison. "
        f"[Every checkpoint and cohort]({prefix.name}.csv) includes its original and revised rank, edit counts, "
        "quiet output and error rates. The objective weights the rates of different cohorts. It is not pooled CER.",
        "",
        f"Before the amendment **{names[previous[0]['sha256']]}** ranked first. With CW-only scoring "
        f"**{names[winner['sha256']]}** ranks first. "
        f"{sum(old[r['sha256']] != i for i, r in enumerate(ordered, 1))} of {len(rows)} ranks changed. "
        f"The prior release's acoustic weights score {baseline['strict']['objective']:.3%} and {baseline['objective']:.3%}. "
        f"The current leader scores {winner['strict']['objective']:.3%} and {winner['objective']:.3%}.",
        "",
        "## Per-set display edits",
        "",
        "Each pair gives the original count followed by verified-CW scoring. L and R count evidenced cut edges before looking at any output. Unanchored cases retain strict edge scoring. All cases remain in the historical score.",
        "",
        "| Cohort | Eligible / total | Display chars | L | R | Unanchored | v4 | Leader |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, rule in cohorts.items():
        meta = rule["coverage"]
        x = winner["development"][k]
        y = winner["strict"]["development"][k]
        a, b = baseline["strict"]["development"][k], baseline["development"][k]
        lines.append(
            f"| {k} | {x['clips']} / {y['clips']} | {x['characters']} | {meta.get('left', 0)} | {meta.get('right', 0)} | "
            f"{meta.get('no_anchor', 0)} | {a['edits']} → {b['edits']} | {y['edits']} → {x['edits']} |"
        )
    lines += [
        "",
        "## False output on empty references",
        "",
        "| Band | Empty cases | v4 nonempty | v4 chars | Leader nonempty | Leader chars |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k in ("new-20m", "new-40m"):
        s, t = (r["changes"][k]["counts"] for r in (baseline, winner))
        lines.append(
            f"| {k} | {s['excluded_clips']} | {s.get('excluded_nonempty', 0)} | {s.get('excluded_output', 0)} | "
            f"{t.get('excluded_nonempty', 0)} | {t.get('excluded_output', 0)} |"
        )
    lines += [
        "",
        "## Interpretation",
        "",
        "Empty receiver intervals test spurious output and remain a deployment concern. The verified metric measures copy where there is CW. "
        "The cases are correlated, including multiple renderings of the same keyed passages. "
        "Case counts and the weighted objective should not be interpreted as an independent estimate of performance on new senders. "
        "The old quiet audit is not an edge mask. The new index requires time-aligned marked sound on both sides of each permitted cut. "
        "A missing or incompatible anchor, ambiguous overlapping witnesses, a complete extra key or a warped time base gives no waiver.",
        "",
        "## Reproduction",
        "",
        "Use the same frozen development files and 13 review packs as the [evidence builder](edge_evidence.py). "
        "From the repository root put the project directory on PYTHONPATH. Verify the edge manifest with "
        "\u0060python benchmarks/field5/edge_evidence.py --review ../MorseDecode/benchmarks/cw/review --check\u0060. "
        "Run \u0060python -m neural_decoder.select_field5 --tails runs/field5/hdsdr --rescore\u0060, then "
        "\u0060python benchmarks/field5/scoring_report.py\u0060. The prediction cache stores the checkpoint and feature digests. "
        "Every historical score must reproduce before the revised score can be used. The CSV identifies the precise subset for this report.",
    ]
    prefix.with_suffix(".md").write_bytes(("\n".join(lines) + "\n").encode())
    print(len(rows), names[winner["sha256"]], winner["objective"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prefix", type=Path, default=BENCH / "scoring-comparison")
    summary(ROOT, p.parse_args().prefix)
