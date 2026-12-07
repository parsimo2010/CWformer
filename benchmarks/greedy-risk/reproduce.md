# Reproduce the displayed-character training comparison

## Replay the frozen receiver

Run the release benchmark from a CWformer checkout with the published `cwformer-field-greedy.pt`. On the measured Windows configuration use Python 3.12.10, CPU PyTorch 2.11.0, NumPy 2.5.5, SciPy 1.18.1 and SoundFile 0.14.0 with libsndfile 1.2.2. The command downloads the six conversation originals and five club/contest originals when needed, verifies the registered hashes, and uses the saved workstation locks. It measures both paced and unpaced replay, runs every full continuous receiver window and writes the separate off-air-only result. Training checkpoints and training audio are unnecessary for this command.

```powershell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.5.5 scipy==1.18.1 soundfile==0.14.0 imageio-ffmpeg==0.6.0
python benchmarks/greedy-risk/replay_release.py cwformer-field-greedy.pt
```

Completed measurements in the output directory are reused after checking their locks and row counts. For a fresh timing on a different workstation, supply a new directory with `--out runs/my-workstation-replay`. Its `release-benchmark.json` contains the separate corpus results and uninterrupted-window coverage. The original measurement files and per-character ledgers are in the release evidence ZIP.

To audit the published measurements offline, download `greedy-risk-evidence.zip` and the released `.pt` file. The command below uses Python's standard library to verify each archive member, recompute Levenshtein edits from the actual emitted strings and recalculate received-only latency from final marks and wall-clock writes.

```powershell
python benchmarks/greedy-risk/check_evidence.py greedy-risk-evidence.zip cwformer-field-greedy.pt
```

The supplemental `cwformer-prior-study-evidence.zip` contains both earlier frozen studies' ledgers, development selections and training traces. To reconstruct it after reproducing those studies, run the following from the checkout. The verifier recomputes the unpaced edit counts and checks that the complete paced and unpaced delivered strings agree on each passage.

```powershell
python benchmarks/greedy-risk/prior_evidence.py --out runs/greedy-risk/final/cwformer-prior-study-evidence.zip --receipt runs/greedy-risk/final/prior-study-receipt.json
```

The following checkout supplies the 1,174 historical receiver WAVs. The optional argument adds their unpaced micro-CER to the same report. The benchmark only reads PCM from this directory.

```powershell
git clone --filter=blob:none --no-checkout https://github.com/parsimo2010/MorseDecode.git data/regression-input
git -C data/regression-input sparse-checkout set --no-cone '/benchmarks/cw/audio/hdsdr-20m-*'
git -C data/regression-input checkout --detach 278d871a327d6a2a7bfb03ccc699987b523568c7
python benchmarks/greedy-risk/replay_release.py cwformer-field-greedy.pt --historical-audio data/regression-input/benchmarks/cw
```

## Reconstruct training and selection

The four studies completed 86,500 optimizer updates across 30 training runs. The deployed lineage consists of the released single acoustic checkpoint, its transferred wideband receiver retained at update 750, and 4,500 updates of real-context training. The other runs compared alternatives. In the last seven-candidate comparison, the real-context EMA retained the lowest registered development objective (0.110107). The expected-edit arm at update 4,500 reached 136/1,645 on local 20 m development and 98/2,565 on local 40 m, with a weighted objective of 0.112655. The earlier and later selections produced byte-identical deployment packages. [Selection and error counts](workstation/selection.json) · [Learning curves](workstation/training-inventory.json) · [Original training logs](workstation/training-curves.zip)

The selected 4,500-update checkpoint records 2,290 reviewed batches, 1,106 original-field batches, 531 synthetic batches and 573 hybrid batches. Its reviewed sampler drew 2,032 examples from the new 40 m original and 1,635 from the new 20 m original, with 29,393 verified keys seen across all reviewed sources. These are training draws with replacement. Both local validation tails stayed outside the sampler.

For training reproduction, the release also supplies the wideband parent, crop-control parent and selected unpackaged training snapshot at their original relative paths. Extract these from the repository root. The standalone receiver instructions above require only the deployed weights. [Training snapshot identities](workstation/training-snapshots.json)

```powershell
gh release download v0.4.0 -R parsimo2010/CWformer -p cwformer-training-snapshots.zip --dir runs/greedy-risk
python -m zipfile -e runs/greedy-risk/cwformer-training-snapshots.zip .
```

Start with the released v3 single network and follow the three earlier studies to reconstruct its wideband descendant and the development-selected incumbent. The acoustic parent for all three new training arms is `runs/continuous-field/trials/crop/ema-1500.pt`. The independent spacing observations refer only to the reviewed windows of the sixteen training conversation dates. The two local development tails, six conversation confirmation sessions, five replication sessions and the historical 20 m capture never supply a gradient. [Initial acoustic adaptation](../greedy-field/) · [Wideband training](../receiver-views/train-and-score.md) · [Continuous context and audio provenance](../continuous-field/reproduce.md) · [Selection rule](protocol.md)

The local recorder also saved `HDSDR_20261207_002720Z_7014kHz_RF.wav`, SHA-256 `441e538ff68e07b6db411488062731a799fc4ca94dc6c364b55fa1f1ae5f4db2`. This 40.064-second pre-run ended about 31 seconds before the long 40 m capture at the same receiving station. It was unused for training, development and final scoring.

The two independent corpora include received signals, the recording stations' own transmitted sidetones and passages of uncertain origin. Before replay, we also registered every passage containing only independently confirmed received signals and every verified quiet passage. This pool has 165 passages, 942 display characters, 752 keyed characters, 12 sender handoffs and ten quiet intervals. Seven distinct recordings contribute received characters and an eighth contributes quiet. Results include the error, latency and throughput gates on this entire pool alongside both original corpora. Use `python benchmarks/greedy-risk/received_pool.py` to reconstruct the fixed membership from the original station annotations. [Received-only manifest](received-pool.json)

Rebuild the training joins from the bundled observations and run the matched ROCm continuations. Each trial records its examples by source, cold starts, marginalized joins and character-risk batches in the checkpoint. The training log records every 25 updates. The sampled-string objective adapts sequence-discriminative speech recognition to display-character distance and exactly rescores its training candidates under CTC. At deployment the network emits the collapsed acoustic argmax. [Sampling-based edit-risk training](https://www.isca-archive.org/interspeech_2017/shannon17b_interspeech.pdf) · [Sequence-risk training on competing transcripts](https://research.google/pubs/minimum-word-error-rate-training-for-attention-based-sequence-to-sequence-models/)

Both independent readers covered all 131 training WAVs. Of the 9,649 joins inside the literal training passages, 2,040 had two strong matching spacing decisions. Another 7,310 had matching physical boundaries with uncertain or conflicting divisions, 285 lacked a common physical match and 14 crossed a carrier or sender change. At the training crop length, 1,201 of 5,872 reviewed intervals across the four data families contain an eligible ambiguous join. The registered training cap is two per exposure. [Training join identities](training-gaps.json) · [Independent audio measurements](training-spacing-reads.json.gz)

An audio audit before training found that the earlier overlap-add speed change altered the pulse count on 16 of 48 controlled Morse examples. The amended transformation preserved all 14 marks in every example. Its p95 key-up displacement was 0.42 ms. Across 200 transformations of 50 real training clips from 19 captures, p95 carrier displacement fell from 2.70 to 0.59 Hz. Across five frequency bands on the three real receiver-noise recordings, p95 absolute band-power change fell from 1.25 to 0.15 dB. Every output had the requested sample count. The measurements check pulse integrity and spectral similarity on these inputs. [Before-training amendment](tempo-amendment.md) · [Measured original transformation](tempo-audit.json) · [Measured repaired transformation](keying-tempo-audit.json)

```bash
python benchmarks/greedy-risk/training_gaps.py
bash scripts/train_greedy_risk.sh
```

On the Windows CPU, compare the six registered snapshots with the previous development winner. The calibration program uses the original natural and stress development sets. Commit the resulting selection and configuration locks before running either independent field corpus.

```powershell
python -m neural_decoder.select_risk
python -m neural_decoder.calibrate_startup --selection runs/greedy-risk/selection.json --out runs/greedy-risk/selection.json
python -m neural_decoder.package_field runs/greedy-risk/selection.json runs/greedy-risk/final/cwformer-field-greedy.pt
python benchmarks/continuous-field/freeze.py --risk-study --checkpoint runs/greedy-risk/final/cwformer-field-greedy.pt
python benchmarks/continuous-field/replay.py --root runs/greedy-risk/final
New-Item -ItemType Directory -Force runs/greedy-risk/final/archival-regression/frozen | Out-Null
Copy-Item runs/greedy-risk/final/frozen/archive-lock.json runs/greedy-risk/final/archival-regression/frozen/
python benchmarks/receiver-views/replay.py --root runs/greedy-risk/final/archival-regression --checkpoint runs/greedy-risk/final/cwformer-field-greedy.pt --corpus archive
python -m neural_decoder.handoff_eval --catalog data/morsedecode-cw/corpus.json --checkpoint runs/greedy-risk/final/cwformer-field-greedy.pt --threads 2 --startup-silence-ms 0 --out runs/greedy-risk/final/handoffs.json
python -m neural_decoder.handoff_eval --catalog data/morsedecode-cw/corpus.json --checkpoint runs/greedy-risk/final/cwformer-field-greedy.pt --threads 2 --out runs/greedy-risk/final/handoffs-deployment.json
python benchmarks/continuous-field/evidence.py --risk-study --root runs/greedy-risk --out runs/greedy-risk/final/greedy-risk-evidence.zip
python benchmarks/greedy-risk/received_comparison.py --root runs/greedy-risk/final --out runs/greedy-risk/final/received-comparison.json
python benchmarks/receiver-views/portable.py --checkpoint runs/greedy-risk/final/cwformer-field-greedy.pt --lock runs/greedy-risk/final/frozen/confirmation-lock.json --out runs/greedy-risk/final/cwformer-field-greedy-standalone.zip
```

For the isolated release check, give the portable packager `--verify-python PATH_TO_CLEAN_PYTHON` and run `python benchmarks/greedy-risk/verify_bundle.py --python PATH_TO_CLEAN_PYTHON --out runs/greedy-risk/final/isolated-real-replay.json`. It checks every bundled Python module against the source revision in the freeze and compares the delivered text on two complete native sender-handoff windows with the original unpaced ledgers.

The supplemental input-level control uses up to two deterministically selected clips per original natural development capture. Two of the eleven captures have one eligible clip each, yielding 20 clips in total. It scales each entire waveform by 0, −18, −36 and −54 dB in floating point. Carrier, receiver noise, interference and transmission timing retain their original relationships. Use `python benchmarks/greedy-risk/level_control.py --checkpoint runs/greedy-risk/final/cwformer-field-greedy.pt --out runs/greedy-risk/final/development-level-control.json`. This diagnostic is performed after receiver selection.
