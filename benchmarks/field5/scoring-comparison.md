# Development scoring comparison

The [CW-only amendment](scoring.md) was applied to all 64 candidate checkpoints in this comparison. [Every checkpoint and cohort](scoring-comparison.csv) includes its original and revised rank, edit counts, quiet output and error rates. The objective weights the rates of different cohorts. It is not pooled CER.

Before the amendment **carrier1/1500** ranked first. With CW-only scoring **carrier1/1500** ranks first. 43 of 64 ranks changed. The prior release's acoustic weights score 11.474% and 11.045%. The current leader scores 9.076% and 8.514%.

## Per-set display edits

Each pair gives the original count followed by verified-CW scoring. L and R count evidenced cut edges before looking at any output. Unanchored cases retain strict edge scoring. All cases remain in the historical score.

| Cohort | Eligible / total | Display chars | L | R | Unanchored | v4 | Leader |
|---|---:|---:|---:|---:|---:|---:|---:|
| club | 80 / 80 | 522 | 1 | 4 | 0 | 47 → 42 | 38 → 34 |
| conversation-20240114 | 162 / 162 | 490 | 0 | 0 | 0 | 97 → 97 | 93 → 93 |
| conversation-20250202 | 55 / 55 | 352 | 2 | 3 | 0 | 39 → 34 | 31 → 28 |
| dec5 | 37 / 37 | 361 | 0 | 0 | 0 | 21 → 21 | 11 → 11 |
| minus36 | 362 / 362 | 4537 | 0 | 0 | 48 | 782 → 782 | 213 → 213 |
| natural | 362 / 362 | 4537 | 0 | 0 | 48 | 214 → 214 | 170 → 170 |
| new-20m | 363 / 369 | 1645 | 43 | 38 | 0 | 177 → 101 | 232 → 105 |
| new-40m | 689 / 873 | 2565 | 9 | 10 | 0 | 112 → 96 | 130 → 83 |
| rf | 768 / 768 | 4368 | 0 | 0 | 56 | 649 → 649 | 420 → 420 |
| stress | 192 / 192 | 1689 | 0 | 0 | 112 | 338 → 338 | 341 → 341 |
| tail20 | 1238 / 1238 | 8148 | 0 | 0 | 0 | 564 → 564 | 247 → 247 |
| tail40 | 1612 / 1612 | 9996 | 0 | 0 | 0 | 911 → 911 | 393 → 393 |

## False output on empty references

| Band | Empty cases | v4 nonempty | v4 chars | Leader nonempty | Leader chars |
|---|---:|---:|---:|---:|---:|
| new-20m | 6 | 1 | 1 | 5 | 40 |
| new-40m | 184 | 5 | 5 | 29 | 33 |

## Interpretation

Empty receiver intervals test spurious output and remain a deployment concern. The verified metric measures copy where there is CW. The cases are correlated, including multiple renderings of the same keyed passages. Case counts and the weighted objective should not be interpreted as an independent estimate of performance on new senders. The old quiet audit is not an edge mask. The new index requires time-aligned marked sound on both sides of each permitted cut. A missing or incompatible anchor, ambiguous overlapping witnesses, a complete extra key or a warped time base gives no waiver.

## Reproduction

Use the same frozen development files and 13 review packs as the [evidence builder](edge_evidence.py). From the repository root put the project directory on PYTHONPATH. Verify the edge manifest with `python benchmarks/field5/edge_evidence.py --review ../MorseDecode/benchmarks/cw/review --check`. Run `python -m neural_decoder.select_field5 --tails runs/field5/hdsdr --rescore`, then `python benchmarks/field5/scoring_report.py`. The prediction cache stores the checkpoint and feature digests. Every historical score must reproduce before the revised score can be used. The CSV identifies the precise subset for this report.
