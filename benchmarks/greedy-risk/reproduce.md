# Reproduce the displayed-character training comparison

Start with the released v3 single network and follow the three earlier studies to reconstruct its wideband descendant and the development-selected incumbent. The acoustic parent for all three new training arms is `runs/continuous-field/trials/crop/ema-1500.pt`. The independent spacing observations refer only to the reviewed windows of the sixteen training conversation dates. The two local development tails, six conversation confirmation sessions, five replication sessions and the historical 20 m capture never supply a gradient. [Initial acoustic adaptation](../greedy-field/) · [Wideband training](../receiver-views/train-and-score.md) · [Continuous context and audio provenance](../continuous-field/reproduce.md) · [Selection rule](protocol.md)

Rebuild the training joins from the bundled observations and run the matched ROCm continuations. Each trial records its examples by source, cold starts, marginalized joins and character-risk batches in the checkpoint. The training log records every 25 updates. The sampled-string objective adapts sequence-discriminative speech recognition to display-character distance and exactly rescores its training candidates under CTC. At deployment the network emits the collapsed acoustic argmax. [Sampling-based edit-risk training](https://www.isca-archive.org/interspeech_2017/shannon17b_interspeech.pdf) · [Sequence-risk training on competing transcripts](https://research.google/pubs/minimum-word-error-rate-training-for-attention-based-sequence-to-sequence-models/)

Both independent readers covered all 131 training WAVs. Of the 9,649 joins inside the literal training passages, 2,040 had two strong matching spacing decisions. Another 7,310 had matching physical boundaries with uncertain or conflicting divisions, 285 lacked a common physical match and 14 crossed a carrier or sender change. At the training crop length, 1,201 of 5,872 reviewed intervals across the four data families contain an eligible ambiguous join. The registered training cap is two per exposure. [Training join identities](training-gaps.json) · [Independent audio measurements](training-spacing-reads.json.gz)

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
python -m neural_decoder.handoff_eval --catalog data/morsedecode-cw/corpus.json --checkpoint runs/greedy-risk/final/cwformer-field-greedy.pt --threads 2 --out runs/greedy-risk/final/handoffs.json
python benchmarks/continuous-field/evidence.py --risk-study --root runs/greedy-risk --out runs/greedy-risk/final/greedy-risk-evidence.zip
python benchmarks/receiver-views/portable.py --checkpoint runs/greedy-risk/final/cwformer-field-greedy.pt --lock runs/greedy-risk/final/frozen/confirmation-lock.json --out runs/greedy-risk/final/cwformer-field-greedy-standalone.zip
```
