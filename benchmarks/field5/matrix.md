# Keying speed and noise challenge

Run this synthetic diagnostic on the two locked greedy checkpoints without using the outcome to rank development candidates. The [manifest](matrix.json) contains the exact marks, references and SHA-256 of each signed 16-bit waveform. It is independent of the training generator and of the detector injection study. The 480 clips contain 17,220 display characters over 10,971.584375 seconds. Case digest `10fbd9b91715287d2f422a35a135ffc251b3d4ec7444e0d81242fd4395efeff7`.

* Use nominal speeds 3, 5, 9, 18, 30, 45, 65 and 80 WPM. The basic clock is 1.2 seconds divided by WPM. The variable styles change the actual speed.
* Compare a rigid clock, hand timing with correlated speed and weighting changes, a simulated bug with regular dots but widely variable dashes, and unusually erratic hand sending including some long internal pauses. In this last case physically ambiguous boundaries are intentional. Score against the intended random text, including spaces.
* Each speed has three independent random alphanumeric lines repeated across the four styles. Their starting audio offsets are 575, 702 and 815 Hz. Use a fixed drifting, fading carrier and filtered receiver noise. At each fixed speed, style and line reuse all mark times, the carrier and the noise when varying nominal key-down SNR from −8 through −3, +2, +8 and +18 dB. Set power by the median of the inner half of each mark relative to the measured noise in a 250 Hz band. Peak-normalize only after mixing.
* Feed each fresh stream through the shipping 8 kHz input, 120 ms CPU loop through EOF. No supplied pitch, speed, boundaries or timing correction. Score normalized displayed characters, the space-stripped diagnostic and number of exact strings. Use the complete manifest. This test measures accuracy and does not time the receiver.

On Windows from the repository root with the study Python environment, run once per checkpoint. A mismatch with even one regenerated PCM hash fails the replay.

```powershell
python benchmarks/field5/keying_matrix.py --checkpoint runs/greedy-risk/final/cwformer-field-greedy.pt --out runs/field5/final/matrix-v4.json
python benchmarks/field5/keying_matrix.py --checkpoint runs/field5/final/cwformer-field-greedy.pt --out runs/field5/final/matrix-field5.json
```

The design contains 24 distinct messages and 96 independently rendered sending traces. Level cells are paired observations. Do not treat the 480 rows as independent messages. This deliberately difficult single-carrier channel cannot measure the effect of real overlapping stations, sender switches or natural-language spacing. Keep these scores separate from the off-air benchmarks.
