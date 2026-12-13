# CWformer field v5

[Release](https://github.com/parsimo2010/CWformer/releases/tag/v0.5.0) · [Streaming results](../../docs/field5-results.md) · [Matched scores](workstation/receiver-results.md) · [All 70 candidates](final-comparison.md) · [Recordings](https://github.com/parsimo2010/MorseDecode/tree/cw-survey-20261212/benchmarks/cw/review/dec12)

## Decision

The [selection](workstation/selection.json) includes seven prior candidates and 63 snapshots from 27 completed training runs totaling 115,083 updates. All 840 development prediction sets were checked against input and checkpoint hashes. The [scoring amendment](scoring.md) moved 49 ranks and left the same model first. The weighted objective fell from 11.045% for v4 to 8.514% for the winner, compared with 11.474% and 9.076% under the previous rule. These weighted means span overlapping cohorts. Use the paired release table for character error rates.

[Commit 4db2938](https://github.com/parsimo2010/CWformer/commit/4db29385b5d46d5727bcd72e5ee6076e8235cfdd) locked the choice and runtime before test replay. Most test sources had v4 results. Three RF sources were reserved prospectively. Collection stopped at the operator's cutoff. The interrupted run had logged 450 steps, below its first scheduled snapshot. It contributed no scores. The proposed synthetic matrix and supplementary recovered 20 m comparison remained unrun. This release covers the entire original 20 m regression and all twelve development cohorts.

## Model lineage

The [training lock](workstation/training-lock.json) records seeds, optimizer settings, initialization, reference hashes, bank identities and measured usage at every snapshot.

1. Start from the previous local-carrier spliced comparison at 6,000 updates. The [matched combined arm](matched-results.md) at 3,000 updates uses both original field copy and new HDSDR targets with a [measured synthetic receiver](receiver-study.md).
2. Continue through update 9,000 of the [first inventory](inventory-results.md). That snapshot records 45,049 additional training examples drawn from 32 sources. Its full pass completed later.
3. The [balanced continuation](refinement.md) carrier1 uses seed 785492, peak learning rate 0.000005, timing variation probability 0.42, receiver noise probability 0.35, space weight 0.10 and keyed-carrier weight 0.06. Rates apply to eligible examples. At 1,500 updates the continuation had seen 8,127 examples including 4,699 new survey excerpts and 1,037 original field excerpts. It also recorded 4,931 reviewed history keys and 7,214 synthetic keys. Counts include repeat draws. Carrier supervision applies during training. Inference uses one framewise CTC argmax.
4. A larger inventory trial covered 124,087 eligible additions from 55 sources and all 6,198 original training clips. Its best snapshot scored 8.810% on the weighted objective. A subsequent continuation reached 8.684%. The 8.514% winner came from the earlier six-pack bank. The last four published batches never entered a completed training run.

The [training-only analysis](full-audio.md) covers 94.26 channel-hours and 591,951 keyed symbols. Measured 5th, median and 95th percentile speeds were 14.1, 27.3 and 44.4 WPM. In 4,000 simulated examples they were 7.9, 28.2 and 63.2 WPM. Median element jitter increased from 2.4% to 4.8% and the 95th percentile from 7.4% to 17.6%. Median 250 Hz SNR fell from 9.9 to 7.6 dB. The 5th percentile fell from 1.3 to −2.9 dB. Simulations retained measured timing patterns and added fades, noise, echoes, level changes and competing stations. The [pause study](pause-audio.md) found the original generator understated irregular word spacing.

The [scorer](../../neural_decoder/verified_cw.py) uses independently timed keying. It excluded 190 empty development examples, retained 5,920 and found evidence for 110 partial edges. Only one edge qualified across the historical and prospective tests. Reader agreement can select easier signals. A missing reference does not establish silence.

## Reproduction

Set `PYTHONPATH` to the repository root and run the commands from there. Use the [pinned configuration](workstation/confirmation-lock.json). To inspect stored results, verify the downloaded evidence SHA-256, extract the archive into a clean copy of the pinned checkout and add the release checkpoint under `runs/field5/final`. The archive contains cached predictions, per-case timing ledgers, frozen choices and scoring rules. Full paired verification also needs v4 weights and the original reference files.

For development reproduction install the registered catalog, stress cases, tails and original receiver files at the paths in [select_field5.py](../../neural_decoder/select_field5.py). For tests use the v4 benchmark layout and the exact source hashes from the manifests. For the 20 m regression put the original 7,740-clip catalog and WAVs under `runs/field5/dec06`. Use a clean checkout for an independent new timing run.

```sh
python benchmarks/field5/receiver_compare.py development morsedecode --md ../MorseDecode
python benchmarks/field5/receiver_compare.py development v4
python benchmarks/field5/receiver_compare.py development candidate
python benchmarks/field5/release_replay.py confirmation
python benchmarks/field5/release_replay.py replication
python benchmarks/field5/release_replay.py rf
python benchmarks/field5/release_replay.py archive
python benchmarks/field5/release_replay.py 20m
python benchmarks/field5/holdout_receivers.py --md ../MorseDecode
python benchmarks/field5/receiver_results.py
python benchmarks/field5/timing_report.py
```

The two-sample overhang at the end of the historical forty recording uses the original native end rule. The classic comparison uses MorseDecode's default JavaScript decoder with no station hints. The tests reuse v4 unpaced copies whose runtime, manifest and release hashes match. All three receivers replayed the same fresh RF intervals. The original timing pool includes quiet intervals and measures all keyed symbols, including EOF-only and missed ones.

The 46 configured switch streams and four Utah switches use `python -m neural_decoder.handoff_eval` with the original catalog, release checkpoint, two threads and release startup. Supply `--recorded-qso-only ../MorseDecode/recordings` for the latter. The legacy JSON key `v3` denotes the neural reader slot. Check the checkpoint SHA-256 in each report for the actual release. For a full evidence build put the repository root on PYTHONPATH and run `python benchmarks/field5/release_evidence.py` with the locked caches and logs.
