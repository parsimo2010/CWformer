# Timing variation in original field waveforms

The first inventory snapshots improved natural development copy more than the noisy and changing-speed examples. The [new synthetic study](receiver-study.md) still had less within-sender word-gap variation than eligible field audio. For this continuation, vary the timing of an actual training transmission as well as simulating new text.

Select a fraction of survey training clips that are at least 0.7 seconds long with measured speed up to 56 WPM. Stronger changes are limited to 37 WPM and below. Assign a positive time-scale factor to each of at least three contiguous sections of about 0.13 to 0.56 s. Use a mix of correlated and independent perturbations with peak deviation 9–27% or, with probability 0.32 where allowed, 28–43%. Constrain mean stretch to unity by centering the perturbations. The ends do not move. Demodulate at the measured tone, interpolate the complex baseband using the inverse piecewise linear map and remodulate at that same frequency. This preserves the pitch of a pure carrier. Doppler, noise bandwidths and the offset of any neighboring station can change locally. Move the verified edges by the forward map. Do not shorten, delete, merge or add keyed tokens in the references. Use complete clips for this intervention.

A [paired measurement](tempo-check.json) on 2,500 training examples with seed 785383 changed 2,384 waveforms including 554 with estimated SNR at most 5 dB. This used 100% probability where eligible and no added noise. The median per-clip mean absolute endpoint displacement was 33.4 ms. The 99th percentile absolute change in measured tone was 2 Hz.

| Median statistic | Original | With tempo change |
|---|---:|---:|
| Element jitter | 2.5% | 7.3% |
| Letter-gap jitter | 1.2% | 6.2% |
| Word-gap jitter | 3.1% | 7.4% |
| Speed in WPM | 24.7 | 24.7 |
| Tone in Hz | 699.2 | 699.2 |
| SNR in 250 Hz, dB | 9.4 | 9.4 |

Of 2,218 clips with enough evidence for an element-jitter estimate, 37 originally exceeded 10%. That count increased to 617. This is an acoustic check, independent of neural predictions. Run the check on exactly the same training data as the [sender-change study](switches.md).

```sh
python benchmarks/field5/tempo_check.py runs/field5/hdsdr runs/field5/historical runs/field5/hdsdr-extra runs/field5/hdsdr-sweeps runs/field5/historical-sweeps runs/field5/hdsdr-deep --withhold benchmarks/field5/withhold-deep.json --bank runs/field5/refine-bank
```

Use `--tempo-rate` for individual probabilities. The operation occurs after any extra receiver noise and before frontend extraction. It advances a separate seeded random stream. Continue using the real and synthetic mixture, measuring the resulting candidate on the same development sets and objective. No tempo modification or conditional decision is used in deployment.
