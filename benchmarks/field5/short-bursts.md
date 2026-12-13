# Learning on short and uneven passages

A [receiver audit](receiver-study.md) found that measured word-gap variation in the 6.69 s synthesis was smaller than in real transmissions. The original clips also included many very short, partial exchanges. The [new generator](../../neural_decoder/survey_bursts.py) draws one eligible sender profile and an independent message. Preserve the ordered dot, dash and spacing samples from that profile. Introduce correlated tempo variation, occasional step changes, hesitations and different sender weighting. Keep the integer endpoints of complete keys. Center a majority of carriers near the receiver's 700 Hz tuning, with a second, broader distribution. Vary drift and include delayed paths, adjacent activity that is already in progress or arrives after a first key, receiver noise and impulses. When an interferer is present at onset, keep its nominal mark level below that of the target.

Match the training duration quantiles through the upper quartile. Truncate the very long tail at the existing feature budget and allow additional time for very slow senders. Never truncate an included symbol. With the same [six reviewed groups](refinement.md), the [audit](bursts-synthesis.json) used 64,011 timing profiles from 30 eligible training captures, with 5,034 in the irregular or extreme speed pool. There are 14,771 written symbols across 3,500 synthesized WAVs. Every pattern and timed element count was checked before the receiver measurements.

| Measured median | HDSDR | Original synthesis with survey timing | Short passages |
| --- | ---: | ---: | ---: |
| Duration, seconds | 2.39 | 6.69 | 2.46 |
| Character WPM | 23.6 | 20.5 | 23.5 |
| Dash to dot ratio | 2.938 | 2.940 | 2.933 |
| Carrier, Hz | 699.2 | 697.3 | 699.2 |
| 90% bandwidth, Hz | 273.4 | 265.6 | 257.8 |
| SNR in 250 Hz, dB | 9.7 | 7.5 | 7.8 |
| Element jitter | 2.4% | 5.2% | 5.2% |
| Letter jitter | 1.1% | 4.2% | 4.6% |
| Word jitter | 4.5% | 2.1% | 13.8% |
| Word gap relative to nominal | 1.005 | 1.012 | 1.191 |

Short, sparse passages often lack enough observations for some statistics. Measured SNR was ≤5 dB in 1,176/2,891 cases, ≤0 dB in 425/2,891. Jitter exceeded 10% in 609/2,314. There were 300/3,266 at ≤10 WPM and 457/3,266 above 50 WPM. The generator scheduled 459 hesitations, 233 speed changes and 1,504 competing transmissions. Fading, other signals and noise affect the re-estimated SNR and measured timing. The waveform audit distinguishes these from the nominal settings.

## Controlled comparison

Compare the [competition trial](competition.md) with the same parameters and seed plus `--burst-rate .70`. Use a separate output folder `bursts1`. Only survey synthesis changes. Each example uses an independent deterministic draw to preserve all other branch decisions. Use 3,000 updates and both 1,500-update snapshots. Evaluate the [same development mix](protocol.md), including the original stress examples. Retain some longer training passages throughout. Repeat strong variants with a separate seed.

```sh
python benchmarks/field5/synthetic_audit.py --bursts --surveys runs/field5/hdsdr runs/field5/historical runs/field5/hdsdr-extra runs/field5/hdsdr-sweeps runs/field5/historical-sweeps runs/field5/hdsdr-deep --withhold benchmarks/field5/withhold-deep.json --out benchmarks/field5/bursts-synthesis.json --count 3500 --seed 693110
```
