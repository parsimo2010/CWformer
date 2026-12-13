# Development errors before using the additional HDSDR references

Use the [display edit audit](../../neural_decoder/development_audit.py) on the saved greedy development predictions. A spacing-only edit is counted only on a clip where removing ordinary spaces makes the two strings identical. All other clips still count in the ordinary score. Count insertions, deletions and substitutions by a minimum-cost alignment with diagonal transitions first on ties. These diagnostics do not enter the selection formula.

| Development audio | Display characters | v4 | Spliced at 6,000 | Control at 1,500 |
|---|---:|---:|---:|---:|
| Original natural | 4,537 | 214 | 216 | 206 |
| Natural attenuated 36 dB | 4,537 | 782 | 833 | 305 |
| Stress | 1,689 | 338 | 318 | 316 |
| Wider RF views | 4,368 | 649 | 548 | 499 |
| Earlier 20 m | 1,645 | 177 | 211 | 210 |
| Earlier 40 m | 2,565 | 112 | 96 | 106 |

The ordinary control includes random attenuation during training. This explains why it is important to test weak **absolute** signal levels and low **signal-to-noise ratios** separately. At 1,500 steps the control had 110 edits on added noise, 151 on uneven tempo with noise, and 55 on an adjacent station, over 563 characters each. There are 61 spacing-only edits on the original natural set. On the earlier 20 m validation clips, 152 of the 210 edits were insertions of non-space characters. The six reference-empty windows account for 38 total edits. There is a tradeoff between copying weak stations and ignoring neighboring senders.

| New development crops, control at 1,500 | 20 m edits / characters | 40 m edits / characters |
|---|---:|---:|
| All | 493 / 8,148 | 775 / 9,996 |
| At most 5 dB | 183 / 766 | 300 / 1,371 |
| At most 0 dB | 49 / 95 | 26 / 77 |
| At most 10 WPM | 19 / 25 | 18 / 54 |
| Over 10% element jitter | 7 / 19 | 35 / 144 |
| Spacing-only errors over all characters | 52 / 8,148 | 147 / 9,996 |

These categories overlap. Extreme-condition denominators are small and conditioned on successful reference review. Include hard examples in the training comparison and evaluate the effect of direct word-boundary supervision alongside ordinary CTC. Use the fixed development formula across all experiments, with no holdout tuning.

```sh
python -m neural_decoder.development_audit context/ema-4500.pt spliced/ema-6000.pt base/ema-1500.pt --out runs/field5/initial-edit.json
```
