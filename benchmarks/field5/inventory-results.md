# First complete pass over the training inventory

The [full schedule](inventory.md) began with the [matched combined network](matched-results.md) at update 3,000. Its EMA at 9,000 additional updates made the fewest errors on natural development audio. The last snapshot did best on the new local validation tails. The matched parent still performed better on the original stress set and the registered composite objective. The earlier and later local validation regions contain overlapping transmissions, so the counts below are separate comparisons.

| Additional updates | 100 × objective ↓ | Natural | −36 dB gain | Stress | RF views | Earlier 20 m | Earlier 40 m | New 20 m | New 40 m |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Characters | | 4,537 | 4,537 | 1,689 | 4,368 | 1,645 | 2,565 | 8,148 | 9,996 |
| Parent | 9.2340 | 188 | 247 | 311 | 469 | 208 | 111 | 318 | 525 |
| 4,500 | 9.297 | 184 | 210 | 345 | 433 | 228 | 144 | 267 | 412 |
| 9,000 | 9.312 | 174 | 225 | 345 | 420 | 215 | 130 | 238 | 380 |
| 13,500 | 9.392 | 183 | 224 | 346 | 421 | 238 | 127 | 241 | 372 |
| 18,000 | 9.290 | 188 | 223 | 347 | 426 | 230 | 123 | 233 | 370 |
| 18,484 | 9.399 | 185 | 223 | 350 | 429 | 232 | 126 | 230 | 371 |

## Where the gains came from

At the last snapshot the two reserved tails have 601 edits over 18,144 characters (3.31%), down from 843 (4.65%) in the parent and 1,475 (8.13%) in field v4. The [paired analysis](inventory-paired.json) resamples occupied source minutes within each band. The 4.82 percentage point reduction relative to v4 has a 95% resampling interval of 4.31–5.37 points. The two recordings were used for selection. The interval measures variation within these tails and cannot quantify generalization to other receivers or stations.

The [edit analysis](inventory-all.json) shows why the apparently small improvement on natural copy needs checking against other audio. The last checkpoint made 39 more errors than the parent on the original stress set. Even the 9,000-step checkpoint with the best natural score made 34 more stress errors. Use the [controlled refinements](refinement.md) to test improved resistance to noise, speed changes, crop boundaries and co-channel activity.

## Coverage and reproducibility

The [usage counters](inventory1-usage.json) account for a full cycle of the eligible first two survey parts with the initial direct-review exclusions. This includes 92,161 newly verified clips, 453,959 keyed characters across 32 original inputs, all 6,198 earlier training clips and 38,019 keyed symbols in 10,638 previously reviewed intervals. The 836 quiet regions supplied 18,534,633 samples across 896 shorter sections. Synthetic examples included 2,807 irregular timing draws, 1,015 at nominal SNR ≤0 dB and 145 with a stronger competing signal. Newer reviews are accounted for separately.

Use seed 785381, peak rate 0.000007, a 4,096-frame budget, 4,500-update snapshots and the survey cache with SHA-256 `741f64dcf4c75540109ef9b8060440b109b503a915bda4e9ec3db193f3bdfdd4`. After update 4,500 the run resumed from its saved optimizer and generator state in the native Linux training environment. The input plan and accounting must match. Numerical results from different backends can vary. Deployment and timed comparisons remain on Windows.

```sh
python -m neural_decoder.train_field5 --init runs/field5/trials/combined/ema-3000.pt --arm inventory --out runs/field5/trials/inventory1 --seed 785381 --lr 0.000007 --withhold benchmarks/field5/withhold.json --frame-budget 4096 --save-every 4500 --surveys runs/field5/hdsdr runs/field5/historical --bank runs/field5/reviewed-bank --quiet-control --prefetch --preload-pcm
```

The final training EMA SHA-256 is `f3503494b0de2e6164c31a8d2cc77118f39b3febaddedc8b63f54ae93cc5b5ac`. Only [development predictions](protocol.md) enter these choices.
