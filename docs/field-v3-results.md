# CWformer field v3 accuracy and latency

The standalone neural decoder reduced field character error by 33.91% relative to the previous field model. It also reduced continuous multi-sender error from 41.77% in the April release to 13.31%. The main field result comes from one reserved 20 m capture.

## Measured accuracy

| Decoder | Natural validation CER | Held 20 m CER | Held stress CER | Original six clips, edits / 54 |
| --- | ---: | ---: | ---: | ---: |
| Previous field CWformer, beam 5 | 5.91% | 15.50% | 31.78% | 7 |
| MorseDecode | 3.99% | 13.54% | 36.61% | 15 |
| V3, best single network | 4.89% | 10.17% | 20.39% | 6 |
| **V3, standalone release** | 4.72% | 10.25% | 19.49% | 7 |
| V3 with optional MorseDecode passage finalization | 3.75% | 9.64% | 21.29% | 10 |

The standalone release made **922 / 8,998 character edits** in the full streaming test and copied **741 of 1,174 clips** exactly. Symbol error rate was 6.92%. The previous field network made 1,395 edits. Relative CER reduction was 33.91%. Whole-clip and live inference differed on 0 normalized transcripts. The optional assisted result uses known clip endpoints and its own development-calibrated acoustic decision threshold.

Compared with the previous field network, standalone v3 made fewer errors on 292 clips, more on 95 and tied on 787. Compared with MorseDecode, those counts were 239, 239 and 696. There was no timed head-to-head test against human operators.

The smaller single encoder made 915 whole-clip edits on the natural field test and 249 on held perturbations. The two-encoder release made 922 and 238. The published default follows the joint development criterion frozen before these measurements.

### Hard field conditions

| Measured subset | Clips | Characters | Previous neural | MorseDecode | V3 streaming | V3 assisted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SNR at or below 5 dB | 234 | 1444 | 43.63% | 41.90% | 28.32% | 27.01% |
| SNR above 5 through 10 dB | 291 | 2189 | 17.72% | 11.65% | 9.32% | 7.81% |
| SNR above 10 dB | 649 | 5365 | 7.03% | 6.67% | 5.76% | 5.70% |
| Element jitter above 10% | 81 | 437 | 47.83% | 46.00% | 35.47% | 35.24% |
| Tagged QRM | 14 | 92 | 33.70% | 29.35% | 19.57% | 16.30% |
| At or below 20 WPM | 726 | 5429 | 20.04% | 17.54% | 13.00% | 12.12% |
| Above 20 through 35 WPM | 445 | 3542 | 8.53% | 7.20% | 5.90% | 5.62% |
| Above 35 through 45 WPM | 3 | 27 | 18.52% | 40.74% | 25.93% | 37.04% |

| Held field perturbation | Characters | Previous neural | MorseDecode | Standalone v3 | V3 assisted |
| --- | ---: | ---: | ---: | ---: | ---: |
| added-noise | 407 | 31.70% | 38.57% | 20.64% | 22.60% |
| adjacent-station | 407 | 23.59% | 5.65% | 7.62% | 6.39% |
| uneven-tempo-noise | 407 | 40.05% | 65.60% | 30.22% | 34.89% |

### Continuous multi-sender handoffs

Both decoders heard the same quantized PCM. Each ran continuously from the first turn through the last with its released streaming settings. The incoming prefix is the first three keyed symbols or the entire turn when shorter. A prefix counts as exact only if its symbols and assigned insertions are all correct on the session alignment. The fresh-start control feeds the identical incoming audio to a reset decoder. Whole-session CER includes spaces. [Download the WAVs, turn timestamps and keyed references](https://github.com/parsimo2010/CWformer/releases/download/v0.3.0/cwformer-handoff-samples.zip).

| Condition | Sessions | Switches | April CER | V3 CER | April exact incoming prefixes | V3 exact incoming prefixes | V3 exact after fresh start |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Two synthetic fists, 3 Hz / 0.7 WPM apart | 8 | 32 | 11.11% | 2.14% | 32 | 32 | 32 |
| Two synthetic fists, 175 Hz and speed jump | 8 | 32 | 48.07% | 12.02% | 10 | 14 | 31 |
| Two synthetic fists with a competing keyed station | 8 | 32 | 45.34% | 2.54% | 18 | 32 | 31 |
| Real RF channel changes, similar pitch and speed | 8 | 32 | 42.81% | 12.33% | 19 | 27 | 29 |
| Real RF channel changes, different pitch and speed | 8 | 32 | 63.98% | 21.04% | 5 | 21 | 24 |
| Three recorded sources, corpus pitches | 3 | 12 | 38.92% | 22.16% | 5 | 6 | 8 |
| Three recorded sources, same 700 Hz pitch | 3 | 12 | 25.75% | 22.75% | 4 | 4 | 4 |
| **All sessions** | 46 | 184 | 41.77% | 13.31% | 93 | 136 | 159 |

After a switch, the full edit alignment found no matching keyed symbol in one incoming turn for v3 and 44 for April. Across 552 incoming prefix symbols the decoders made 81 and 222 assigned edits respectively. Field RF cases use different tuned channels at least 1.5 kHz apart. Operator identities on those channels are unknown. The recorded-source rotations reuse a small set of three independently sourced recordings, so the turns are correlated. The synthetic texts are random alphanumeric groups.

V3 copied the incoming prefix on 32/32 similar-pitch synthetic handoffs. Abrupt pitch and speed changes yielded 14/32 complete incoming prefixes in continuous use, versus 31/32 from a fresh start on identical incoming audio. A fresh start requires knowing the boundary. The standalone decoder received no such cue.

### Documented on-air handoffs, development replay

These four additional recordings preserve the original RF audio continuously across the switch, including the receiver noise and the gap between operators. All three source captures belonged to validation. Approximate switch times and sender names come from the companion's acoustic review. [Northern Utah recordings](https://github.com/parsimo2010/MorseDecode/blob/278d871a327d6a2a7bfb03ccc699987b523568c7/docs/utah-websdr.md) · [Same-pitch exchange](https://github.com/parsimo2010/MorseDecode/blob/278d871a327d6a2a7bfb03ccc699987b523568c7/docs/utah-morning.md).

| Stations | Pitch (Hz) | Incoming reference prefix | April prefix edits | V3 prefix edits | April session edits | V3 session edits | Characters |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| K9UIY → NF7N | 747 → 833 | DNF | 2 | 3 | 13 | 9 | 65 |
| K3PR → W2GLN | 700 → 584 | K3P | 2 | 0 | 9 | 1 | 37 |
| W2GLN → K3PR | 584 → 700 | RRW | 2 | 0 | 21 | 7 | 76 |
| N8CT → WA3UCR | 743 → 743 | RRY | 0 | 0 | 5 | 2 | 121 |

### Independent synthetic copy

| Condition | Characters | Previous neural, greedy | V3 release | V3 exact clips / 48 |
| --- | ---: | ---: | ---: | ---: |
| clean | 469 | 0.00% | 0.43% | 47 |
| weak | 469 | 52.67% | 37.74% | 2 |
| uneven | 469 | 6.40% | 5.97% | 34 |
| qrm | 469 | 8.96% | 1.71% | 45 |
| combined | 469 | 63.11% | 52.45% | 0 |
| extended | 632 | 24.84% | 6.65% | 36 |

The clean, uneven-timing and adjacent-station conditions were usually readable. When weak signal, uneven timing and a nearby station coincided, the release copied none of the 48 messages exactly.

### Live CPU and emission delay

On the AMD Ryzen AI MAX+ 395 running Windows CPU PyTorch with two threads and one stream, **40.9 ms p95** was needed per 120 ms block. Median was 27.1 ms and p99 was 51.4 ms. There were 0 block deadline misses in 1,723 blocks from 36 evenly spaced test clips. Compute including final flush was 0.272 times audio duration. The full 1,174-clip stream evaluation used four worker processes and is scored separately from this timing measurement.

The 24 sample-timed messages span 12, 22, 35 and 50 WPM. The decoder copied 22 exactly in stream. Among those cases the final-mark-to-character delays were 544 ms median and **734 ms p95**. Across all messages, 272/272 reference marks matched an in-stream emission on an edit alignment, with p95 delay 725 ms. These measurements include the gap and search decisions and one input-block scheduling interval. The timing fixture uses broadband AWGN.

On six continuous streams assembled from 72 held-out turns, the decoder made 89 / 524 edits (16.98% CER). On the same 36-clip timing subset, standalone CER was 10.03% and actual passage-finalizing assisted CER was 15.81%. Assisted partial output can change at a later passage boundary.

| Published W1AW prefix | Condition | Edits / characters |
| --- | --- | ---: |
| 260204 | original | 0 / 139 |
| 260204 | fade-noise | 56 / 139 |
| 260217 | original | 0 / 176 |
| 260217 | fade-noise | 65 / 176 |

For faster text commitment, the same weights accept `--beam 1`. In whole-clip evaluation this configuration scored 10.97% field CER. The greedy search copied 23 of 24 timed fixtures exactly in stream and its matched-character p95 mark-end delay was 347 ms.

Four 30-second negative fixtures produced silence '', noise '', carrier '', impulsive ''. An empty string means no text emitted in that fixture.

### Frozen release settings

The acoustic selection was `runs/v3-acoustic-pilot25.pt`, search `lm`, value `0.15`. The released checkpoint SHA-256 is `7e3662061153b252bb7eec2d1bb6d620d19cfbfb4d408748b0c7031e0b2d5c1e`. The optional passage method selected `adaptive` with threshold 5. Training used the Radeon 8060S under ROCm. Final accuracy and latency use Windows CPU PyTorch. [Machine-readable metrics](field-v3-metrics.json).


The default standalone release uses 75% of the structured Morse-spelling model and 25% of the earlier carrier/keying model. Download the two-encoder checkpoint for the reported streaming result or the independently selected single-encoder checkpoint for a smaller model. Optional passage finalization requires a checkout of the pinned MorseDecode repository and Node.

```bash
python -m neural_decoder.listen_fusion cwformer-field-v3.pt --wav recording.wav \
    --adaptive --threshold 5 --morsedecode "$MORSEDECODE"
```

## What was scored

Character error rate (CER) is the sum of Levenshtein insertions, deletions and substitutions divided by reference characters. Lower is better. Spaces count. The public scorer uppercases, collapses whitespace and expands BT and AR prosigns. The benchmark archive also reports symbol error rate with bracketed prosigns counted as single symbols and spaces omitted. Exact copy requires the entire normalized clip to match.

The main field evaluation uses 1,174 reviewed clips, 8,998 characters and 90.91 minutes of audio from a single 20 m RF capture. The earlier public benchmark had already exposed this capture to the MorseDecode project and reported an earlier CWformer score on it. V3 used the other partitions for gradients, checkpoint selection, search weights and fallback calibration. Development captures and the test capture differ in speed, noise and traffic. SNR and jitter slices use the companion catalog's measurements. Tags can overlap. Differences of a few edits on small slices deserve particular caution.

The perturbed field test uses a different seed from development. It takes 64 held-out parents at measured SNR of at least 10 dB and creates three cases per parent. The first adds equal-RMS noise near the station in a nominal 250 Hz band. The second places a second real transmission about 6 dB down and 65–160 Hz away, starting 250 ms later. The third adds the same noise and varies tempo locally. RMS includes key-up gaps, so these fixtures have no claimed exact post-mix key-down SNR. They test interventions on actual receiver audio. The six original holdout clips have only 54 characters.

The independent synthetic test uses a different keyer, carrier generation, fade, receiver-noise measurement and random-number sequence from training. Each condition uses 48 two-group messages. Weak cases use −1 to +5 dB in 250 Hz. Adjacent interferers start later and are 5–10 dB below the target, 55–155 Hz away. The combined condition applies weak signal, uneven timing and the interferer together. The extended-symbol condition also inserts one punctuation character or prosign.

## Reproduce with the release checkpoint

Set `CATALOG` to the pinned companion `benchmarks/cw/corpus.json`. The published checkpoint carries its search settings and any neural character prior inside the file. These commands use the standalone decoder.

```bash
gh release download v0.3.0 -R parsimo2010/CWformer -p cwformer-field-v3.pt
python -m neural_decoder.field_eval --checkpoint cwformer-field-v3.pt --catalog "$CATALOG" --split test
python -m neural_decoder.field_challenge --catalog "$CATALOG" --split test --out runs/held-stress
python -m neural_decoder.field_eval --checkpoint cwformer-field-v3.pt --catalog "$CATALOG" --split test \
    --challenge runs/held-stress/cases.json
python -m neural_decoder.synthetic_eval cwformer-field-v3.pt --out runs/independent-synthetic.json
python -m neural_decoder.stream_benchmark --checkpoint cwformer-field-v3.pt --catalog "$CATALOG" \
    --workers 1 --threads 2 --limit 36 --out runs/timing.json
python -m neural_decoder.latency_eval cwformer-field-v3.pt --threads 2 --out runs/emission.json
```

To reproduce the comparison with the April v0.2.0 release, install `onnxruntime` and unpack the original ONNX release into a directory. The command below scores both decoders on identical PCM and writes the complete session WAVs.

```bash
gh release download v0.2.0 -R parsimo2010/CWformer -p cwformer-onnx.zip
unzip -o cwformer-onnx.zip -d runs/april
python -m neural_decoder.handoff_eval --catalog "$CATALOG" --checkpoint cwformer-field-v3.pt \
    --april-release runs/april --out runs/handoffs.json --render runs/handoff-audio
python -m neural_decoder.handoff_eval --catalog "$CATALOG" --checkpoint cwformer-field-v3.pt \
    --recorded-qso-only "$MORSEDECODE/recordings" --april-release runs/april \
    --out runs/utah-replay.json --render runs/handoff-audio
```

The two ARRL W1AW recordings and their reference-prefix endpoints come from the companion's public test fixtures. The long conversation evaluation joins held-out real turns with 450–1,250 ms gaps while preserving decoder state. Source code, seeds, comparison models and training data construction are described in the [design review](field-v3-design.md). The [release](https://github.com/parsimo2010/CWformer/releases/tag/v0.3.0) includes the weights and detailed benchmark outputs.
