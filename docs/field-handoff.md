# Next session · CW architecture and synthetic-plus-real training

The experiments proposed in this earlier handoff are documented in the [v3 design review](field-v3-design.md) and [measured results](field-v3-results.md).

## Start in CWformer

Use the existing CWformer checkout as the primary working folder. Run the next session, training commands, and benchmarks from there. There is no need to start in the Windows home directory. If the work expands to editing MorseDecode itself, add its checkout as a second project folder or open a separate session there.

In the existing Windows checkout, `data/morsedecode-cw` is a local directory junction to MorseDecode's `benchmarks/cw`. It works from Windows and WSL. Use `data/morsedecode-cw/corpus.json` for `--catalog`. The link and recordings are not tracked, the source of truth stays in MorseDecode, and updates to that catalog are visible through the link. Check the catalog hash before comparing to an earlier run. Keep the original benchmark data unchanged for reproducibility, and record the MorseDecode commit and catalog hash for new runs.

On a fresh Windows checkout, recreate the link from within CWformer. Change `$corpus` if the MorseDecode checkout lives elsewhere.

```powershell
$corpus = Join-Path $env:USERPROFILE 'MorseDecode\benchmarks\cw'
New-Item -ItemType Directory -Path data -Force | Out-Null
New-Item -ItemType Junction -Path data/morsedecode-cw -Target $corpus
Get-FileHash data/morsedecode-cw/corpus.json
```

On a native Linux checkout, `mkdir -p data` and `ln -s /absolute/path/to/MorseDecode/benchmarks/cw data/morsedecode-cw` provide the same layout. In WSL with the working tree on the Windows drive, reuse the Windows junction.

## Reuse the measured baseline

- The current live checkpoint is `runs/field-balanced/best.pt`. Its SHA-256 is `59d18d703cc75232612be4f56b96147c163327bea0cb0c467ffa69a13b7db57d`. Use greedy decoding for live copy. Use beam width 5 when reproducing the selected accuracy result. `runs/warm-final/comparison.json` has the frozen scores and `runs/morsedecode.jsonl` has the classical predictions. These are local artifacts, not files a fresh clone downloads.
- [Results and live command](field-results.md) · [ROCm setup and training reproduction](field-decoder.md). The original comparison used MorseDecode `278d871`, catalog SHA-256 `646bd6852ede29229e07a4f3c5b8640eadde5bb608c566dc8402c8ae7a5cded7`. On the 20 m test, CER was 15.50% for CWformer and 13.54% for MorseDecode. CWformer won some difficult clips, but MorseDecode won the low-SNR and tagged interference groups overall.
- The warm run already combines real field clips with synthetic replay in `neural_decoder/train_field.py`. The simulator is in `morse_generator.py`, with QSO text in `qso_corpus.py`. The smaller 8 kHz CTC pilot only reached 96.94% validation CER, or 68.61% after the short distillation run. That rules out those checkpoints, not 8 kHz input or small causal models in general.

## Suggested next experiment

1. **Reassess the architecture before extending training.** Use the warm causal Conformer as the control. Compare one architecture or frontend change at a time under the same training data and budget. Start with a short/long aperture CW frontend or an auxiliary key-down and symbol-boundary prediction head. The short aperture preserves fast element edges, while the long aperture helps separate nearby tones. Use the simulator's exact timing for auxiliary supervision. Do not assume the smaller model failed because of sample rate alone. Architecture, initialization and the CTC training regime all changed in that pilot.
2. **Build the synthetic-plus-real schedule as a first-class experiment.** Compare the existing warm-start mix against a clean-to-hard synthetic curriculum followed by real-heavy adaptation with synthetic replay. Measure progress on separate real validation captures throughout. Use exact synthetic labels for timing and target-station identity, and vary sending speed and spacing, filter bandwidth, fading, drift, receiver gain, static and adjacent keyed interference. Include unkeyed carriers and noise-only negatives. Keep a fixed simulator seed set for comparisons and keep field-derived variants with their parent capture. Do not train on benchmark derivatives of held-out recordings.
3. **Collect the gaps, not just more clips.** Prioritize independent weak 5–10 dB sessions, slow or uneven hand sending, closely spaced operators and long handoffs. Keep continuous receiver audio or IQ with tuned pitch, bandwidth, UTC and intended station. Independently transcribe the literal copy and mark uncertain passages. Reserve several entire new sessions before tuning. Add off-air negative spans so false emissions are measured per minute.
4. **Decide on prospective accuracy and latency.** Compare to the unchanged MorseDecode baseline and the warm neural control on the same audio. Track overall and per-regime CER, false emissions, streaming compute and mark-end-to-emission delay. A hybrid is a separate experiment. If you test one, learn when to trust CWformer from inference-time signals on development captures, not from reference labels or catalog measurements that would be unavailable live. Report the standalone and hybrid scores separately.

Suggested starter prompt for the next session:

> Read `docs/field-handoff.md` and the existing training code. Reproduce the warm CWformer control using `data/morsedecode-cw/corpus.json`. Evaluate the streaming architecture, change it if the evidence supports a better design, and run a controlled synthetic-plus-real training comparison on the AMD GPU. Keep the new test captures untouched during development and compare both accuracy and emission delay against MorseDecode.
