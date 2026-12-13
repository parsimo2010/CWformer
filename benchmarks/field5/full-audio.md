# Real and simulated receiver measurements through the timing review

The second full training inventory uses the [13 review groups](full-training-audio.json) through [the timing exclusions](withhold-timing.json). These counts refer to training and omit 5,078 overlaps with earlier training, 13 interference exclusions across the review and 160 other exclusions. Measure 124,087 additional eligible clips from 55 recordings using the guide from the independent survey. They contain 591,951 keyed symbols, 704,013 display characters and 94.26 hours of channel audio. Different stations can be sending during the same minute of RF time.

Use the same meter on [4,000 generated receivers](full-synthesis.json), seeds 675300 through 679299. Their 44,293 keyed symbols have known edges. The generator resamples the element, letter and word clocks of real senders. The donor pool has 78,973 passages from 53 recordings, including 9,631 with unusual speed or timing. The remaining 45,114 examples lack enough information for donor timing. Keep their original signals in acoustic training. The audit covers the standard 6.69 second training generator. Short real cuts often contain few characters, making the counts conditional on a measurable feature. No inference from CWformer enters either side.

| Measure | Real, 5th / median / 95th | Generated, 5th / median / 95th |
| --- | --- | --- |
| Character speed, WPM | 14.1 / 27.3 / 44.4 | 7.9 / 28.2 / 63.2 |
| Dash to dot | 2.63 / 2.94 / 3.57 | 2.32 / 2.92 / 3.86 |
| Element jitter, % | 0 / 2.4 / 7.4 | 1.4 / 4.8 / 17.6 |
| Letter gap in units of three dots | 0.91 / 1.01 / 1.47 | 0.81 / 1.08 / 1.61 |
| Word gap in units of seven dots | 0.81 / 1.01 / 2.15 | 0.80 / 1.02 / 1.98 |
| Word gap jitter, % | 0 / 5 / 31.6 | 0.1 / 2.2 / 21.5 |
| 250 Hz SNR, dB | 1.3 / 9.9 / 30.4 | −2.9 / 7.6 / 21.5 |
| RMS, dBFS | −27.5 / −15.6 / −9.6 | −47.5 / −18.1 / −12.8 |
| Mark level span, dB | 0.4 / 3.4 / 10.4 | 1.9 / 4.9 / 14.4 |
| Within-mark frequency MAD, Hz | 0.09 / 0.89 / 4.16 | 0.31 / 2.30 / 9.23 |
| 90% occupied bandwidth, Hz | 23 / 281 / 438 | 23 / 266 / 711 |

| Condition | Recorded clips | Simulated clips |
| --- | ---: | ---: |
| At most 5 dB | 27,684 / 123,941 (22.3%) | 1,525 / 3,996 (38.2%) |
| At most 0 dB | 3,053 / 123,941 (2.5%) | 501 / 3,996 (12.5%) |
| At most 10 WPM | 553 / 124,087 (0.45%) | 363 / 4,000 (9.1%) |
| Over 40 WPM | 10,427 / 124,087 (8.4%) | 1,222 / 4,000 (30.6%) |
| Over 50 WPM | 2,716 / 124,087 (2.2%) | 624 / 4,000 (15.6%) |
| Element jitter over 10% | 1,762 / 108,031 (1.6%) | 1,018 / 3,965 (25.7%) |
| Mark level span over 10 dB | 5,023 / 88,139 (5.7%) | 776 / 3,895 (19.9%) |

The recorded passages have 11,175 flagged nearby carriers including 2,430 stronger neighbors. The simulation deliberately mixes 933 keyed rivals, 1,163 delayed paths, 1,522 examples with fading, 2,546 recorded backgrounds and 1,005 impulse noise examples. An inserted rival can be weak, late or off the target. Insertion and acoustic detection have different denominators. All real clips are retuned around 700 Hz during extraction. The simulated pitch extends beyond this range for deployment on untuned audio.

The generator exceeds the observed tails in level, element jitter, drift within marks and speed. Long and variable word gaps are exceptions. There are only 8,926 real and 1,740 generated examples with multiple measurable word gaps. Real short cuts also overweight isolated transmissions and the confidence filter can remove ambiguous spacing. A separate training trial should address variation within a message and remeasure it with the same meter. These are properties of independently legible clips, with no claim of an unbiased distribution of everything on air.

Use [survey_acoustics.py](survey_acoustics.py) and [synthetic_audit.py](synthetic_audit.py) with the ordered survey paths for `hdsdr historical hdsdr-extra hdsdr-sweeps historical-sweeps hdsdr-deep wide wide-sweeps hdsdr-burst historical-extra external hdsdr-faint hdsdr-timing`, the same `--withhold benchmarks/field5/withhold-timing.json`, and `--count 4000 --seed 675300` for the synthetic pass.
