# Evaluate recorded CW

Run from the checkout root with NumPy, SciPy, SoundFile and ONNX Runtime. A manifest is JSON with one object per passage in `cases`. Use unique string IDs, paths relative to the manifest or `--audio-root`, and literal transcripts. Optional start and end are seconds on the source clock. The default is the entire first channel. Other metadata is preserved. Set `uncertain` to true to retain the prediction and exclude that case from aggregate scoring.

```json
{"cases":[{"id":"sample","path":"sample.wav","text":"CQ CQ DE W1AW K","wpm":20,"channel":0}]}
```

Save the example as `sample.json` in the repository root and run the following command.

```bash
python -m evaluation.run --manifest sample.json --audio-root web --model web/int8.onnx --output report.json
```

Each case starts a fresh stream. The report records references, hypotheses, metadata, edit counts, elapsed time, model and manifest hashes, and character and word error rates. Scores use Levenshtein edits divided by reference length, aggregated by summing counts. Rates with no denominator are null. Empty references still count insertions. Display text is uppercase with whitespace collapsed, `=` expanded to `<BT>` and `+` to `<AR>`. Words split at spaces.

## Real-HF v1

Use the existing [locked RF manifest](../benchmarks/local-carriers/rf-reference.json) directly. This benchmark covers 322 independently reviewed passages from three observing stations on 20 m and 40 m, including 128 tagged with moderate interference and 16 with weak signals. Tags overlap. Only accepted passages are scored. The [protocol](../benchmarks/local-carriers/rf-protocol.md) describes uncertain gaps, mark timing, the three source recordings and exclusion of their entire event dates from training and selection. Preserve those exclusions.

If the 15 demodulated WAVs are absent, follow the source preparation instructions in that protocol. From the checkout root with the training dependencies available, run the following commands. The first command downloads and verifies original recordings and can be skipped with existing audio.

```bash
python benchmarks/local-carriers/rf_holdout.py
python -m evaluation.run --manifest benchmarks/local-carriers/rf-reference.json --audio-root runs/local-carriers/rf-holdout/audio --output runs/rf.json --cache runs/rf-frames
gh release download v0.3.0 -R parsimo2010/CWformer -p cwformer-field-v3-single.pt
python -m evaluation.analysis runs/rf.json runs/rf-frames cwformer-field-v3-single.pt
```

For export comparisons, repeat the evaluation with `--model runs/export/fp32.onnx`, `ff.onnx` and `int8.onnx`, using separate output and cache paths. For the received subset, take the IDs in [received-pool.json](../benchmarks/greedy-risk/received-pool.json) from the [confirmation](../benchmarks/continuous-field/confirmation.json) and [replication](../benchmarks/receiver-views/replication.json) cases. Exclude the ten empty references. Use their respective native source directories from [release replay](../benchmarks/field5/release_replay.py). Do not pool the corpora.

## Field v5 INT8 findings

The greedy receiver made **49/1,529 display edits (3.20% CER)** and **40/497 word edits (8.05% WER)**. Errors occurred in 32 of 322 passages. The following categories partition the edits in one minimum-edit alignment. Equally good alignments may move errors between adjacent characters.

| Error | Edits | Share | Example reference → output |
|---|---:|---:|---|
| Character substitution | 28 | 57% | SP1KQR 5NN 28 → BP1KQR 5NN 28 |
| Character deletion | 14 | 29% | EW7LO TE → W7LO TE |
| Missing space | 5 | 10% | ER 5NN2 → ER5NN2 |
| Extra space | 2 | 4% | TESTUA → TEST UA |

Prioritize keyed character substitutions in the next training comparison. Check mark recognition at the beginning of short passages on separate development audio, including similar prefixes at weak levels. The examples identify an error pattern. They do not establish an acoustic cause. Keep this RF set for regression only.

**Confidence.** For each non-space emission, use the posterior on the first frame of its greedy CTC run. Align keyed symbols with the reference, counting a prosign once. Below 0.70, 11/50 emitted symbols were wrong (22%). At or above 0.70, 17/1,290 were wrong (1.32%). The receiver underlines low scores and leaves the literal output intact. This is an empirical warning threshold, not a calibrated probability of correctness. It cannot flag deletions or word gaps.

**Context.** The comparison uses the same cached INT8 frames, the released v3 width-five prefix beam and its eight-token prior at weight 0.35. The beam can defer commitment for 16 output frames. The control uses greedy decoding alone.

| Decoder | Character edits | Word edits | Callsign-like words exact | Numeric/exchange words exact |
|---|---:|---:|---:|---:|
| Greedy | 49/1,529 | 40/497 | 102/110 | 47/48 |
| Context | 53/1,529 | 41/497 | 102/110 | 47/48 |

Context improved character edits in two clips, worsened three and tied 317. Retain greedy. The subgroup counts use exact aligned words and the pattern rules in [analysis.py](../evaluation/analysis.py). They proxy callsigns and numeric exchanges and include fragments. They do not verify actual station identities.

## Retraining regression

Field v5 addressed [gain sensitivity and real timing variation](../benchmarks/field5/README.md). Compared with v4, errors at −36 dB on 4,537 validation characters fell from 782 to 213. RF errors fell from 194 to 49. [Matched field results and regressions](field5-results.md) include the reused received-only benchmark, historical 20 m, development stress and handoffs.

Run the existing independent synthetic renderer on each released checkpoint with `python -m neural_decoder.synthetic_eval CHECKPOINT --threads 2 --beam 1 --out report.json`. This uses full-sequence features and 48 matched seeds per row. It measures the acoustic checkpoints separately from the streaming ONNX deployment.

| Regime | Characters | v4 edits | v5 edits |
|---|---:|---:|---:|
| Clean | 469 | 0 | 0 |
| Weak | 469 | 172 | 157 |
| Uneven | 469 | 31 | 19 |
| QRM | 469 | 10 | 10 |
| Combined | 469 | 235 | 233 |
| Extended symbols | 632 | 3 | 6 |

Extended symbols regressed by three edits. Combined impairments remain difficult, with about half the characters wrong. These synthetic scores complement the locked off-air test.

## Blind operator comparison

Use the RF report produced above. The preparation command samples eight passages per source with seed 20261219, from verified references of at least four display characters. It uses no predictions for selection. Keep the private answer key with the coordinator.

```bash
python -m evaluation.operator runs/operator --report runs/rf.json
python -m evaluation.operator runs/operator --responses responses.csv
```

Give only `operator.zip` to an experienced CW operator who has not seen the references or receiver output. Request a single normal-speed pass, the completed CSV, experience and listening setup. Freeze their responses before comparison. Run the second command with the returned CSV. It compares both readers on the same passages, reports character, word and subgroup errors and lists ambiguous rows separately. Keep the uncertainty count alongside the scores. This short, balanced sample is not an estimate of performance on the entire corpus. No human baseline has yet been collected.
