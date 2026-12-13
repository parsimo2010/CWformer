# Refinement after the first complete training pass

All twelve [continuations](refinement.md) use the same inventory1 step 9,000 parent, AdamW schedule and balanced mixture. The lowest [development objective](protocol.md) in this group came from additional supervision of the keyed carrier at 1,500 updates. The same model made more errors on the original stress set than the [earlier combined parent](matched-results.md). Results from these comparisons guide subsequent experiments. The off-air test sets remain outside selection.

## Matched development scores

The first two numeric columns are 100 times the weighted objective. Lower is better. The remaining columns are edit counts at the lower objective of the two snapshots in each row. The absolute gain comparison preserves SNR. The two last-quarter comparisons have separate denominators from the earlier local clips in the objective.

| Run | 1,500 | 3,000 | Natural | −36 dB gain | Stress | Tail 20 m | Tail 40 m |
|---|---:|---:|---:|---:|---:|---:|---:|
| Characters | | | 4,537 | 4,537 | 1,689 | 8,148 | 9,996 |
| balanced1 | 9.3305 | 9.3629 | 175 | 209 | 359 | 242 | 389 |
| timing1 | 9.3550 | 9.2635 | 176 | 213 | 341 | 243 | 389 |
| edges1 | 9.3111 | 9.3389 | 170 | 209 | 355 | 240 | 412 |
| handoff1 | 9.5158 | 9.5635 | 169 | 222 | 349 | 247 | 381 |
| reception1 | 9.3627 | 9.3422 | 180 | 222 | 344 | 246 | 393 |
| qrm1 | 9.1359 | 9.2848 | 171 | 204 | 343 | 235 | 392 |
| carrier1 | **9.0763** | 9.1931 | 170 | 213 | 341 | 247 | 393 |
| bursts1 | 9.2357 | 9.3195 | 181 | 213 | 340 | 242 | 385 |
| risk1 | 9.3210 | 9.3522 | 170 | 212 | 360 | 231 | 385 |
| qrm2 | 9.3925 | 9.5520 | 186 | 213 | 350 | 249 | 384 |
| paired1 | 9.5224 | 9.3902 | 179 | 225 | 357 | 256 | 399 |
| background1 | 9.2037 | 9.1900 | 175 | 216 | 348 | 247 | 388 |

Run with seed 785492 except qrm2 and paired1, which use 785622. The timing recipe adds 0.42 local tempo perturbation, 0.35 receiver noise and 0.10 internal spacing weight. For edges1 replace the tempo changes with 0.38 [edge cropping](edges.md). Relative to timing1, handoff1 uses a 0.50 [sender switch rate](switches.md), reception1 a 0.65 [alternate reception rate](reception.md), qrm1 and qrm2 a 0.40 [competitor rate](competition.md), carrier1 a 0.06 [carrier weight](objectives.md) and risk1 a 0.08 string risk weight. Add 0.70 [short simulation rate](short-bursts.md) to qrm1 for bursts1, 0.10 [consistency weight](consistency.md) to qrm2 for paired1, and 0.55 [background rate](backgrounds.md) to carrier1 for background1.

Repeating the competition setting with a second seed changed the 1,500-step objective from 9.1359 to 9.3925. That difference exceeds the difference between qrm1 and carrier1. The relative merits of these recipes remain uncertain. The [full edit ledger](refinement-edits.json) includes all 24 snapshots.

## Low signal, speed and variable timing

The [paired minute resampling](refinement-paired.json) uses the same draws for each model. The two newly surveyed local tails contain 2,850 clips. The change in micro-CER from v4 to carrier1 at 1,500 is −4.60 percentage points with a within-recording central 95% range of −5.18 to −4.05. Among the clips at or below 5 dB the range is −16.43 to −12.45. This procedure covers neither variability between new stations nor reuse of development audio for selection. The groups overlap.

| Measured condition | Characters | v4 | Combined 3,000 | Inventory 9,000 | Carrier 1,500 |
|---|---:|---:|---:|---:|---:|
| All | 18,144 | 1,475 | 843 | 618 | 640 |
| ≤5 dB | 2,137 | 550 | 302 | 230 | 240 |
| ≤0 dB | 172 | 82 | 51 | 43 | 47 |
| ≤10 WPM | 79 | 35 | 21 | 17 | 21 |
| Element jitter >10% | 163 | 48 | 30 | 21 | 23 |
| Weak and irregular | 43 | 20 | 13 | 8 | 10 |

Only three display characters exceed 45 WPM here. Use the separate [controlled speed study](matrix.md) to diagnose that range after freezing the final choice.

## What changed in the stress set?

The [same 64 natural transmissions](stress-refine.json) were perturbed three ways. Recording-level counts combine the three copies of each passage. Comparing combined at 3,000 to carrier1 at 1,500, the net 30 additional errors comprise 32 edits saved and 62 added. Sixteen passages improved, 27 worsened and 21 tied over the three copies. Two of six source recordings improved. One recording accounted for 22 extra edits. Of the 30 extra edits, 17 were non-space substitutions and eight were non-space deletions.

The adjacent signal caused 51 → 64 errors, uneven tempo with noise 162 → 177, and added noise alone 98 → 100. Grouping by original duration, clips over three seconds went from 242 to 270 errors on 1,311 characters, shorter clips from 69 to 71 on 378. At ≤20 WPM the count fell from 164 to 155 on 564 characters. From above 20 to 35 WPM it rose from 147 to 186 on 1,125. At the second training seed qrm2 gave 160 and 190 in the same speed groups. The direction holds for this related recipe but it is still the same development audio. These results motivate testing the amount of adaptation from the combined parent and the acoustic context available around individual keys.

## Reproduce the diagnostics

Use an existing development cache with the named snapshots and the locked v4 datasets.

```sh
python -m neural_decoder.development_audit context/ema-4500.pt combined/ema-3000.pt inventory1/ema-9000.pt balanced1/ema-1500.pt balanced1/ema-3000.pt timing1/ema-1500.pt timing1/ema-3000.pt edges1/ema-1500.pt edges1/ema-3000.pt handoff1/ema-1500.pt handoff1/ema-3000.pt reception1/ema-1500.pt reception1/ema-3000.pt qrm1/ema-1500.pt qrm1/ema-3000.pt carrier1/ema-1500.pt carrier1/ema-3000.pt bursts1/ema-1500.pt bursts1/ema-3000.pt risk1/ema-1500.pt risk1/ema-3000.pt qrm2/ema-1500.pt qrm2/ema-3000.pt paired1/ema-1500.pt paired1/ema-3000.pt background1/ema-1500.pt background1/ema-3000.pt --out runs/field5/refinement-edits.json
python benchmarks/field5/compare_development.py context/ema-4500.pt combined/ema-3000.pt inventory1/ema-9000.pt carrier1/ema-1500.pt qrm2/ema-1500.pt background1/ema-1500.pt balanced1/ema-1500.pt timing1/ema-3000.pt qrm1/ema-1500.pt paired1/ema-1500.pt background1/ema-3000.pt --out runs/field5/refinement-paired.json
python benchmarks/field5/stress_change.py combined/ema-3000.pt context/ema-4500.pt inventory1/ema-9000.pt carrier1/ema-1500.pt qrm2/ema-1500.pt background1/ema-1500.pt --out runs/field5/stress-refine.json
```
