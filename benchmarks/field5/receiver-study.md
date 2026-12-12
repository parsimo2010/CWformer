# Learning from the new HDSDR training copy

The [HDSDR audio analysis](hdsdr-training-audio.json) covers 74,846 eligible extracts, 384,089 non-space symbols and 67.22 hours summed across simultaneous and sequential carriers. There are 16 original capture hashes. The [locked references](https://github.com/parsimo2010/MorseDecode/tree/368503f/benchmarks/cw/review/dec12/accepted) include 2,999 additional training clips that intersect earlier CWformer training and are excluded here. No statistics here use validation, guard regions or held-out recordings. Conditioning on agreement of two readers limits what can be inferred about unreadable reception.

The [new synthetic audit](hdsdr-synthesis.json) draws a single training sender per example. There were 51,818 eligible timing profiles. The rest lacked support for at least one timing statistic. Use the actual ordered mark and gap lengths normalized by the observed dit and cycle each series from a random position. Fall back to nominal word gaps for a sender without observed word boundaries. Train on different text. Choose one quarter of profiles from short dits, long dits and irregular keying. For the rest, draw a capture uniformly before drawing a profile. Perturb the measured speed or resample toward the tails. Preserve variable weighting, including mostly regular dots and uneven dashes. Occasionally add an echo with a second Doppler shift, fluctuating level, a stronger late-arriving adjacent station, impulsive noise and receiver noise from checked training originals. Calibrate the target on mark interiors before adding noise and interference. Record settings and remeasure the resulting waveform. The [previous synthetic recipe](synthesis.md) remains the matched comparison.

| Median statistic | HDSDR | New synthetic |
|---|---:|---:|
| Character WPM | 23.6 | 20.5 |
| Dash / dot | 2.938 | 2.940 |
| Letter / word gap relative to nominal | 1.005 / 1.005 | 1.045 / 1.012 |
| Element jitter | 2.4% | 5.2% |
| Carrier, Hz | 699.2 | 697.3 |
| 90% occupied bandwidth, Hz | 273.4 | 265.6 |
| SNR in 250 Hz, dB | 9.7 | 7.5 |
| Key down, dBFS | −14.7 | −18.1 |
| Within-clip 90th to 10th percentile mark power spread, dB | 4.11 | 4.95 |
| Median change across successive marks, dB | 0.78 | 1.43 |
| Absolute pitch deviation within marks, Hz | 0.85 | 2.14 |

| Stress condition | HDSDR | New synthetic |
|---|---:|---:|
| SNR ≤5 dB | 16,848 / 74,823 | 958 / 2,497 |
| SNR ≤0 dB | 1,800 / 74,823 | 359 / 2,497 |
| Element jitter >10% | 1,105 / 66,854 | 642 / 2,474 |
| Speed ≤10 WPM | 474 / 74,846 | 269 / 2,500 |
| Speed >50 WPM | 176 / 74,846 | 309 / 2,500 |
| Mark level span >10 dB | 4,231 / 56,215 | 442 / 2,437 |

The 6.69 s simulations last longer than the median 2.39 s real crop. Long gaps can be easier to estimate on those simulations. Median word-gap jitter was actually lower at 2.1% vs 4.5%. This limits how well they model hesitation. Use real training copy throughout. Keep pre-receiver SNR settings separate from measurements of the filtered mixture. The 2,500 simulated windows have 23,698 symbols. All identities matched their timed keying. There were 737 delayed paths and 583 interfering stations, 56 of which were stronger than the intended station. Use this variant in later trials after the matched comparison.

## Level control on unchanged v4 weights

All six development groups were compared at two independent calibration settings using the current and 63 preceding 10 ms feature frames. Apply up to 42 dB power correction before the numerical log floor. The simulation of a quiet receiver is a fixed 36 dB attenuation of both carrier and noise at constant SNR. Improving this number alone does not establish better weak-signal performance.

| Development errors | Original | [High target](causal-gain.json) | [Lower target](causal-gain-low.json) |
|---|---:|---:|---:|
| Quiet / 4,537 | 782 | 225 | 290 |
| Normal / 4,537 | 214 | 265 | 216 |
| Stress / 1,689 | 338 | 404 | 336 |
| Club / 522 | 47 | 42 | 43 |
| Local 20 m / 1,645 | 177 | 214 | 174 |
| Local 40 m / 2,565 | 112 | 152 | 121 |

Prefer the lower log-power target of 2.75 over 6.25 for subsequent training. The tradeoff is a smaller rescue of extremely low absolute levels and fewer regressions elsewhere. Continue to include unmodified receivers in selection.

## Reproduction

From the repository root with the pinned original catalog, timing guide, source manifests and HDSDR review installed as `runs/field5/hdsdr`, run

```sh
python -m neural_decoder.survey_cache runs/field5/hdsdr --out runs/field5/hdsdr-bank
python benchmarks/field5/survey_acoustics.py runs/field5/hdsdr --bank runs/field5/hdsdr-bank --out benchmarks/field5/hdsdr-training-audio.json --workers 2
python benchmarks/field5/synthetic_audit.py --surveys runs/field5/hdsdr --out benchmarks/field5/hdsdr-synthesis.json --count 2500 --seed 675300
python benchmarks/field5/level_check.py
python benchmarks/field5/level_check.py --reference 2.75 --out benchmarks/field5/causal-gain-low.json
```
