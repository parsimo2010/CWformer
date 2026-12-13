# Matched field training results

Of the four [controlled continuations](training.md), using the new off-air crops together with the more difficult simulation gave the lowest [development objective](protocol.md) at all three snapshots. Use the step 3,000 combined network as the first [full inventory](post-review.md) parent. Its SHA-256 is `dcd1a49c74337f496c7239c2274eb5e29526be7245d1552b0aeec3ed4d12329a`. The following comparisons use development data only.

| 100 × objective, lower is better | 1,500 updates | 3,000 | 4,500 |
| --- | ---: | ---: | ---: |
| Prior data and earlier synthetic | 10.2520 | 10.2663 | 10.3486 |
| Prior data and measured stress | 10.1212 | 9.8481 | 9.8444 |
| New real and earlier synthetic | 10.0039 | 9.6950 | 9.7758 |
| New real and measured stress | 9.6724 | **9.2340** | 9.3969 |

All four use seed 586132 and the same spliced 6,000 parent chosen in the previous development stage. That parent scored 10.8966 and the field v4 incumbent scored 11.4738. The objective combines unlike cohorts and is not a character error rate.

## Equal-budget ablation

Each cell counts display edits at update 3,000, except for the released v4 reference. The last rows overlap the two local validation tails. The two earlier local sets have different segmentation and some of the same transmissions. Do not sum rows.

| Development audio | Characters | v4 | Prior | Measured | Real | Both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Natural | 4,537 | 214 | 220 | 195 | 203 | 188 |
| Same audio at −36 dB gain | 4,537 | 782 | 288 | 268 | 269 | 247 |
| Stressed | 1,689 | 338 | 312 | 327 | 316 | 311 |
| RF | 4,368 | 649 | 498 | 484 | 463 | 469 |
| Earlier 20 m | 1,645 | 177 | 207 | 182 | 236 | 208 |
| Earlier 40 m | 2,565 | 112 | 111 | 99 | 105 | 111 |
| Resurveyed 20 m | 8,148 | 564 | 514 | 467 | 349 | 318 |
| Resurveyed 40 m | 9,996 | 911 | 817 | 738 | 562 | 525 |
| Both resurveyed tails | 18,144 | 1,475 | 1,331 | 1,205 | 911 | 843 |
| At most 5 dB | 2,137 | 550 | 496 | 473 | 318 | 302 |
| At most 0 dB | 172 | 82 | 73 | 74 | 51 | 51 |
| At most 10 WPM | 79 | 35 | 39 | 28 | 29 | 21 |
| Element jitter above 10% | 163 | 48 | 39 | 43 | 31 | 30 |
| At most 5 dB and high jitter | 43 | 20 | 18 | 19 | 15 | 13 |
| At most two seconds | 2,411 | 346 | 323 | 310 | 201 | 194 |

Introducing the new real data removed 420 errors from the original-data continuation on the two tails. Changing only the simulation removed 126. The joint reduction was 488, including 194 in the low-SNR subset. On the stress set the combined model made 98 added-noise errors, 162 uneven-tempo-plus-noise errors and 51 errors with a nearby station. Absolute attenuation leaves SNR constant and is a separate gain robustness test.

The previously reviewed 20 m windows remain a regression. Combined training made 149 non-space insertions against v4's 115. The [edge study](edges.md) examines this failure mode. Only three reference characters in the two newer tails exceed 45 WPM. Do not extrapolate the low-speed improvement to that range. See the [separate speed diagnostic](matrix.md).

## Sampling and reproducibility

The [paired comparison](matched-delta.json) groups all simultaneous stations by the minute on the original clock in which a clip starts, separately within each capture. It draws 4,000 bootstrap replicates of the 19 and 26 occupied minutes with replacement, repeating the same draws across models. The v4 to combined micro-CER change is −3.48 percentage points, with a central 95% range of −3.95 to −3.02. At most 5 dB it is −11.61 points, with a range of −12.96 to −10.21. This is a sensitivity check within two reused development recordings. Adjacent minutes can contain the same operator, conditions repeat, and these examples informed model selection. The ranges exclude variability between sessions and between training seeds.

With cached scores from `neural_decoder.select_field5`, reproduce the [full edit counts](factorial-edits.json) and paired check from the repository root.

```sh
python -m neural_decoder.development_audit context/ema-4500.pt spliced/ema-6000.pt base/ema-3000.pt measured/ema-3000.pt real/ema-3000.pt combined/ema-3000.pt --out runs/field5/factorial-edits.json
python benchmarks/field5/compare_development.py context/ema-4500.pt base/ema-3000.pt measured/ema-3000.pt real/ema-3000.pt combined/ema-3000.pt --out runs/field5/matched-delta.json
```
