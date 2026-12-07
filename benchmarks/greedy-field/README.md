# Greedy field evaluation

CWformer reads one mono receiver channel. The benchmark uses one permanent-output greedy CTC stream, 120 ms input blocks, two PyTorch CPU threads and one interop thread. Live PCM and replay share the same initial acoustic state, streaming sample-rate conversion, acoustic frontend, Conformer state, argmax, output writes and EOF finalization. Select the initial state on development audio and initialize only once per open stream, including multi-sender recordings. [Receiver](../../neural_decoder/greedy_receiver.py) · [Benchmark](../../neural_decoder/field_replay.py) · [Startup comparison](startup-study.md)

## Capture history

The starting single checkpoint has SHA-256 `22573152ef644ec95bc0633c6accc4a6f0a9a48fb1b4855aeafc56365bbccef5`. Its field lineage follows the April synthetic acoustic model, real-field warm adaptation, and v3 spectral, keying and spelling training. V3 also compared other architectures and search methods on the same development captures. The release includes a text prior. This receiver directly collapses acoustic argmax frames. [V3 lineage](../../docs/field-v3-design.md) · [Release](https://github.com/parsimo2010/CWformer/releases/tag/v0.3.0)

| Material | Use |
|---|---|
| 6,198 field crops, 20 original hashes | Weight updates. These are 19 Gqrx originals from November 22, 23 and 29 and the December 6 00:04:59 UTC 40 m HDSDR original. Field-derived synthetic, tempo-shifted, mixed and concatenated training audio inherits its parents' partition. The measured mark archive supplies training keying supervision. The three receiver-noise files also contribute training audio. |
| 362 natural crops, 11 original hashes | Training checkpoint retention and model selection. Seven Utah receiver hashes (November 19), three NA5B hashes (November 20), and HDSDR 40 m on December 5. |
| 192 development stress cases | Three seeded perturbations for each of 64 development parents. Every target parent and interfering clip is checked against the natural development partition. Natural and perturbed CER receive weights of 0.70 and 0.30. |
| 1,174 crops, 8,998 literal characters, 7,004 keyed symbols | Main published 20 m comparison. One 48 kHz IQ capture from December 6 at 17:04:25 UTC. Multiple renders of a transmission are correlated. The capture was source-isolated from weight updates. Its published error analysis informed subsequent engineering. |
| Six old holdout crops, four hashes | Earlier evaluation used three original sources. Two entries contain alternative renders of the same S57LC reception. The earlier W1AW practice evaluations also remain historical. |
| Three archive sessions | Independent reference collection. The source metadata identifies a mid-1980s ship/USCG Miami exchange, reception of N1EA/MM by W1YT in Florida around 1988, and Buss1000's Quincy 40 m recording of November 2, 2013. Their dates, events and capture identities are distinct from the field sessions and earlier public tests. The Freesound source ID is 204968. The previous off-air Freesound test used 165450. |

The machine-readable inventory identifies the hash, original filename, partition, crop count and development-stress roles of each capture. It pins the corpus, noise recordings and archival downloads. The companion checkout revision is `278d871a327d6a2a7bfb03ccc699987b523568c7`. [Capture inventory](captures.json) · [MorseDecode corpus](https://github.com/parsimo2010/MorseDecode/tree/278d871a327d6a2a7bfb03ccc699987b523568c7/benchmarks/cw) · [Maritime recording provenance](https://www.qsl.net/n1ea/morse_recordings.htm) · [Quincy recording provenance](https://freesound.org/people/Buss1000/sounds/204968/)

## Reference construction

Two independent readers received anonymous, whole-session mono WAVs with no prior transcript or candidate output. They inspected local spectra, demodulated carrier envelopes, Morse element lengths and gap timing. Repeat reads checked fades, switches and competing tones, including the upper half of the review passband. The archive contains both copies and mark evidence. Reconciliation and the treatment of disputed spaces were frozen before model scoring. [Protocol](protocol.md) · [Frozen reads](readers.json.gz) · [Scored reference and exclusion ledger](archive.json) · [Reference lock](reference-lock.json)

The independent reference contains 619 CER characters and 484 keyed characters. Its 63 scoring windows cover 424.36 s of 613.48 s. One window is confirmed receiver noise. The longest continuous scoring window covers over two minutes of a ship-to-shore exchange. Four directed sender changes have verified incoming copy. The Quincy file also includes receiver retunes and concurrent callers. The verified intervals and unscored intervals are both included in the manifest.

The published 20 m review contains each letter's constituent marks in `review/dec06-20m/decisions.jsonl.gz`. The exporter checks the capture and PCM identities and matches transcript and edges to every scored WAV. A new independently blinded check sampled four weak, three uneven, three QRM-tagged and two general clips. The reader matched 70 of 73 reference keyed symbols with a confirmed endpoint. Absolute differences were 4.25 ms at the median, 10.33 ms at p95 and 13 ms at maximum. Eight of twelve transcripts matched exactly including spaces. Three differed only in spacing. The remaining clip was read as `LUCK B` versus published `LACK B`, with uncertain letters marked by the reader. The historical comparison retains all original labels. [Spot-check evidence](20m-spotcheck.json.gz)

## Reconstruct the inputs

Run from the repository root. Place the pinned companion corpus at `data/morsedecode-cw`, or supply its path with `--catalog`. The archive preparer verifies all three downloaded MP3 files and reconstructs the readers' mono PCM using libsndfile 1.2.2, SciPy 1.18.1 and NumPy 2.5.5. Scoring opens each native-rate recording and performs conversion incrementally during replay.

```bash
python benchmarks/greedy-field/prepare.py --out runs/strict-field
python -m neural_decoder.field_challenge --catalog data/morsedecode-cw/corpus.json --split valid --out runs/v3-challenge-valid
python benchmarks/greedy-field/catalog_manifest.py --out runs/strict-field/20m.json --provenance runs/strict-field/captures.json
python benchmarks/greedy-field/reference_archive.py --reads benchmarks/greedy-field/readers.json.gz --out runs/strict-field/archive.json
```

The original development stress manifest also contains previously computed classical transcripts, which the acoustic selector ignores. To reproduce its exact historical file digest after generating the WAVs, download `field-v3-evaluation.zip` from v0.3.0 and copy its `stress-manifests/valid.json` to `runs/v3-challenge-valid/cases.json`. Rerun the catalog exporter to reproduce the byte-identical capture inventory. The expected development manifest SHA-256 is `836e8cfc94e94ec61834064a03db631a9fc0b25592454c9c13798d9269f34a2d`.

## Train and select

Place the released `cwformer-field-v3-single.pt` in `runs/v3-publication`. Use the pinned companion revision to reconstruct the training mark cache. All new acoustic weights descend from the released single-network weights. The initial matched runs vary the word-gap loss across two seeds. The next comparison crosses measured-sender synthesis with a causal timing branch. Three additional runs compare continued training, training with microphone-style startup and no imposed edge spaces, and additional supervision on the legal CTC alignment. A final matched pair evaluates self-conditioned CTC. For each run preserve its best development checkpoint and its final within-run exponential moving average. Select a single parameter state using FP32 greedy scores.

```bash
python -m neural_decoder.mark_targets --catalog data/morsedecode-cw/corpus.json --morsedecode "$HOME/MorseDecode" --out runs/v3-marks.json
bash scripts/train_greedy_field.sh
bash scripts/train_greedy_rhythm.sh
bash scripts/train_greedy_margin.sh
bash scripts/train_greedy_interctc.sh
python benchmarks/greedy-field/select_trials.py
python -m neural_decoder.package_field runs/strict-field/selection.json runs/strict-field/cwformer-field-greedy.pt
python benchmarks/greedy-field/freeze.py --selection runs/strict-field/selection.json --checkpoint runs/strict-field/cwformer-field-greedy.pt --out runs/strict-field/frozen
```

Use the GPU Python environment for the four training scripts and the Windows CPU environment for selection, packaging and benchmarking. The original run uses the `keytrack` feature cache under the WSL home directory. Both operating systems share the data and run directories. SHA-256 identifies the exact evaluated weights. Retraining with different software or hardware can give different weights.

## Run the measurements

Use the frozen configuration for both modes. Native source reads, channel conversion, resampling, queued samples, acoustic features, network state, greedy output and synchronous text delivery are within the measurement. Scores and reference alignment run outside the timed path. Latency is computed for matching in-stream keyed symbols. Per-character records separately identify missed, substituted, inserted, and EOF-only symbols. The published 20 m regression uses identical startup settings for the starting and selected acoustic models.

For repeated symbols, timing alignment first minimizes edit count, then maximizes exact matches, then minimizes the total distance between available audio time and independently marked character ends. The measured latency always uses the monotonic delivery clock after the permanent text write. No upper latency cutoff enters alignment. An apparent match emitted before the audio for that reference could have arrived is listed in the ledger. The 800 ms coverage count uses all reference keyed symbols as its denominator.

```bash
root=runs/strict-field
model="$root/cwformer-field-greedy.pt"
python -m neural_decoder.field_replay --lock "$root/frozen/archive-lock.json" --checkpoint "$model" --manifest benchmarks/greedy-field/archive.json --audio-root "$root/sources" --out "$root/archive-unpaced.json"
python -m neural_decoder.field_replay --lock "$root/frozen/archive-lock.json" --checkpoint "$model" --manifest benchmarks/greedy-field/archive.json --audio-root "$root/sources" --out "$root/archive-paced.json" --paced --compare "$root/archive-unpaced.json"
python -m neural_decoder.field_replay --lock "$root/frozen/published_20m-lock.json" --checkpoint "$model" --manifest "$root/20m.json" --audio-root data/morsedecode-cw --out "$root/20m-unpaced.json"
python -m neural_decoder.field_replay --lock "$root/frozen/published_20m-lock.json" --checkpoint "$model" --manifest "$root/20m.json" --audio-root data/morsedecode-cw --out "$root/20m-paced.json" --paced --compare "$root/20m-unpaced.json"
python benchmarks/greedy-field/results.py --root "$root"
```

The self-conditioned CTC comparison inserts a character-posterior projection after the sixth Conformer layer. The remaining six layers receive that evidence in the same acoustic forward pass. The intermediate head trains against the literal transcript. Its feedback projection starts at zero so both comparison arms start from identical output scores. [Nozaki and Komatsu, Interspeech 2021](https://www.isca-archive.org/interspeech_2021/nozaki21_interspeech.html)

After both replays, run the historical handoff fixtures and collect the training traces, reference manifest, permanent emissions, per-character ledgers and baseline comparisons. The evidence exporter checks the release checkpoint and every development candidate against the recorded digests.

```bash
python -m neural_decoder.handoff_eval --catalog data/morsedecode-cw/corpus.json --checkpoint "$model" --threads 2 --out "$root/handoffs.json"
python benchmarks/greedy-field/evidence.py --root "$root" --out "$root/greedy-field-evidence.zip"
```

The first unpaced archive replay stopped at the Quincy EOF. Its 8 kHz review window ends 34 microseconds beyond the native MP3, after the last keyed mark. The scorer now checks every window before replay and caps sub-review-sample trailing padding at physical EOF. The report records the two native frames trimmed, the scorer hash and the original reference lock. The complete replay uses the same selected weights and literal references. The other 62 archive intervals and all 1,174 historical clips retain their declared bounds.
