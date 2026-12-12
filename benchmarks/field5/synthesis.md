# Measured sender and receiver simulation

The analysis uses only the original 6,198 training clips across 20 original capture hashes. It keeps measured values missing when a passage does not support the statistic. The [training summary](prior-training-audio.json) includes calibrated PCM levels, bandwidth, pulse-to-pulse fading, pitch variation and timing. An independent [render audit](synthesis.json) measures 2,500 synthetic 6.69 s windows using the same code, with exact keyed endpoints. It also records settings before noise and interference. The measured key-down minus background estimate can differ from that setting, especially in fades or strong interference.

| Metric | Earlier training | New synthetic |
|---|---:|---:|
| Median pitch | 699.2 Hz | 699.2 Hz |
| Median character speed | 29.5 WPM | 27.4 WPM |
| Median dah to dit ratio | 3.012 | 3.000 |
| Median letter / word spacing relative to nominal | 1.008 / 0.956 | 1.030 / 0.997 |
| Median within-clip 90th to 10th percentile mark span | 2.8 dB | 3.9 dB |
| Median key-down level | −9.2 dBFS | −17.1 dBFS |
| Median SNR in 250 Hz | 17.8 dB | 10.4 dB |
| SNR ≤5 dB | 86 / 6,191 | 765 / 2,498 |
| SNR ≤0 dB | 3 / 6,191 | 321 / 2,498 |
| Element jitter >10% | 61 / 6,087 | 647 / 2,479 |
| Speed ≤10 WPM | 8 / 6,193 | 278 / 2,499 |
| Speed >50 WPM | 6 / 6,193 | 288 / 2,499 |
| Mark level span >10 dB | 43 / 5,909 | 173 / 2,419 |

The generator borrows observed ratios for marks, element gaps, letter gaps and word gaps from a single training sender at a time. It cycles through that sender's measurements and varies speed, weighting and local timing. Some senders have regular dots and more variable dashes. Shape each pulse with finite rise and fall, vary carrier frequency and level continuously, and add correlated fading, independently keyed neighboring traffic, impulsive static and mixtures of receiver noise and filtered Gaussian noise. Calibrate signal and noise separately before adding the other station. Preserve complete symbols, with explicit distinctions between procedural signals and separately keyed letters. Neither a decoder nor previous test errors select the text.

The 2,500 windows used 2,126 draws from measured timing donors and 1,594 excerpts from three registered training noise files. The recipes include 554 competing stations, 677 deep-fading windows and 633 with impulsive noise. The audit confirms substantially wider bandwidth and lower gain as well as harder timing. It measures a deliberately challenging component of the training mixture. The real examples and easier simulation component remain important to avoid specializing in this artificial distribution.

From the repository root, with the pinned catalog, timing guide, receiver recordings and sibling MorseDecode checkout in place, run

```sh
python benchmarks/field5/acoustics.py
python benchmarks/field5/synthetic_audit.py
python -m pytest tests/test_field5_audio.py
```
