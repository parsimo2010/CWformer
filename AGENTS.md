# Working on CWformer

CWformer copies the intended Morse station from receiver audio and emits text while the operator is sending. The active run starts from `runs/v3-publication/cwformer-field-v3-single.pt` in release `v0.3.0`. Deploy one acoustic network with framewise CTC argmax. Measure on the Windows CPU with two threads and 120 ms blocks. The gates are below 9% corpus CER including spaces, single-stream RTF below 1, and paced p95 final-mark-to-permanent-correct-character delay below 800 ms. The Raspberry Pi 5 figure is an estimate relative to this workstation.

Use all 1,174 clips of the published 20 m capture as the main historical comparison. Its earlier results informed development. Preserve the capture-isolated natural and stress development partitions for selection and lock independent off-air sessions, literal references and acoustic endpoints before first scoring. Keep the receiver running through confirmed sender switches and report the first three incoming keyed symbols. Current work tests measured word-gap supervision, replay with individual training senders' timing distributions, and a multiscale causal keying-context branch. The reference protocol, original-capture inventory and reconstruction scripts live in [benchmarks/greedy-field](benchmarks/greedy-field/).

## Starting point

The wider receiver experiment recovers synchronized real RF views, compares a three-band frontend with the released narrow frontend, and adapts to the new 20 m and 40 m recordings. Keep the last quarter of each new original for development, with a one-minute separation from training. Independent readers establish keyed text and mark ends. Five separate public reception dates supply the additional final benchmark. Preserve the complete historical 20 m regression. [Selection and recording protocol](benchmarks/receiver-views/protocol.md)

Both long local captures are now finalized. They supply 925 reviewed 20 m training crops and 1,837 reviewed 40 m training crops before pseudo-labels. A separate matched adaptation compares five older contest receptions against local-only training, using an entire sixth event for development. Record the original 23-candidate winner and use the registered five-finalist development rule to freeze one receiver before replaying any of the five final sessions. The deployment bundle, all three gates and received-only results must refer to that same checkpoint. [Training commands and partitions](benchmarks/receiver-views/train-and-score.md) · [Cross-station comparison](benchmarks/receiver-views/contest-study.md)

For the greedy goal, compare against **943 edits / 8,998 characters (10.48% CER)** using the released v3 single acoustic weights and the published cropped-WAV startup. The same weights made 1,520 edits (16.89%) with zero prehistory. The difference from 943 to the 809-edit ceiling is 134 edits. Development replay favored 160 ms of quiet initial history on the released weights. Apply the declared development comparison again to the selected weights and initialize only once per physical stream. [Matched greedy measurements](benchmarks/greedy-field/workstation/released-greedy-baseline.json) · [Startup protocol](benchmarks/greedy-field/startup-study.md)

| Measure | Field v3 baseline |
| --- | --- |
| Natural 20 m field test | 922 edits / 8,998 characters (10.25% CER), 741 of 1,174 clips exact. Under 9% requires at most 809 edits, a net reduction of 113. |
| Weak reception and irregular timing | 28.32% CER at or below 5 dB measured SNR. 35.47% CER above 10% element jitter. |
| Continuous sender handoffs | 13.31% whole-session CER across 46 sessions. The first three keyed symbols were exact after 136 of 184 switches. April v0.2.0 scored 41.77% and 93 of 184 on the same audio. |
| Near-real-time operation | Two Windows CPU threads on the Ryzen AI MAX+ 395. Processing took 40.9 ms p95 per 120 ms block, with no misses in 1,723 blocks. The final mark to displayed character took 725 ms p95 across matched characters. |

V3 uses native 8 kHz audio, three spectral windows (14, 25 and 64 ms), a 10 ms hop and 50 output frames per second. Two 12-layer streaming Conformers share the frontend. The default combines the Morse-spelling model (75%) and the carrier/keying model (25%) before a width-five prefix beam with a small neural character prior. Use the bundled search settings to reproduce v3. MorseDecode supplies reviewed audio, an independent baseline and an optional passage decoder. Score the standalone neural path for the proposed goal. [Design and training](docs/field-v3-design.md) · [Measured results](docs/field-v3-results.md) · [Machine-readable metrics](docs/field-v3-metrics.json)

## Where to spend the next training run

1. **Word spacing.** In 170 imperfect field-test clips the entire sequence of non-space characters was correct. Those clips accounted for 231 of the 922 edits. On development recordings, measure inserted and omitted spaces by sender speed, local gap duration and signal strength. Test a word-boundary predictor that uses recent mark and gap lengths, and sample real senders' spacing distributions in the synthetic generator. Keep ordinary spaces in the official CER.
2. **Reacquisition after a handoff.** With abrupt pitch and speed changes, v3 copied 14 of 32 incoming prefixes exactly in the continuous stream. A fresh start on identical incoming audio yielded 31 of 32. Test whether acoustic evidence of a change can shorten the influence of the previous sender. Include similar-pitch senders, uninterrupted single-sender passages and a weaker adjacent station so that breaking into a word gap or switching to interference counts against the candidate.
3. **Weak and uneven copy.** Replay real receiver noise, drifting or fading signals, irregular hand timing and interfering keyed stations. Compare changes under the same training budget and check both field and synthetic validation. Repeat the strongest comparisons with multiple seeds. In the v3 spelling stage, natural validation CER was 5.03% at step 2,100 and 5.44% at step 4,500. A longer schedule is an experiment in its own right.

The existing corpus is sufficient to begin. For new recordings, retain continuous audio, the reference station, source sample boundaries and literal copy with uncertain intervals marked. Assign whole original captures to partitions before extracting clips, changing tempo or mixing noise and stations. Reserve complete new sessions from different operators or receivers for a blind comparison.

## Training and evaluation

- The reproducible v3 recipe starts from `field-balanced-init.pt`. For a new experiment that continues v3 training, initialize from an individual acoustic checkpoint. The local `runs/v3-keycode/best.pt` and `runs/v3-keytrack/best.pt` contain the two main training branches. Use a new output directory for each run. The local training host uses ROCm under WSL and the Windows environment runs CPU decoding and timing. [Training script](scripts/train_field_v3.sh) · [ROCm setup](docs/field-decoder.md#reproduce)
- The v3 corpus is `benchmarks/cw/corpus.json` in `~/MorseDecode` at commit `278d871a327d6a2a7bfb03ccc699987b523568c7`. The pinned copy in this checkout is `data/morsedecode-cw/corpus.json`. It has 6,198 training clips from 20 capture hashes and 362 natural validation clips from 11. V3 selected on 70% natural validation CER and 30% perturbed validation CER. Record the selection rule, seeds and data revisions for the new run.
- Select checkpoints and search settings on development data, then freeze the candidate and evaluate it on the published 20 m capture. That capture is a regression benchmark with known errors. Score fresh reserved sessions separately. Preserve the existing scorer, including spaces and prosign normalization, and report edit counts and denominators.
- Final tests must include continuous multi-sender audio with decoder state carried through every switch. Report whole-session CER and incoming-prefix accuracy, including the abrupt-change and similar-pitch conditions. Score four documented Utah on-air handoffs separately as development replays. Also report low-SNR, uneven-timing and QRM results, single-stream compute time per block, and mark-to-character delay. [Benchmark commands and downloadable handoff recordings](docs/field-v3-results.md)
- Use `neural_decoder/train_field.py` for field training, `weak_signal.py` and `hybrid_audio.py` in the same directory for waveform generation, and `listen_field.py` for deployed inference. The April ONNX package and its synthetic curriculum remain available for historical comparison. [Release weights, logs and predictions](https://github.com/parsimo2010/CWformer/releases/tag/v0.3.0)

To reproduce the standalone baseline on this checkout in PowerShell, run the following from the repository root. Use `--split valid` for development. The full published field result uses all test clips. The separate single-stream timing comparison uses one worker and two threads.

```powershell
$checkpoint = 'runs/v3-publication/cwformer-field-v3.pt'
$catalog = 'data/morsedecode-cw/corpus.json'
.\.venv-win\Scripts\python.exe -m neural_decoder.stream_benchmark --checkpoint $checkpoint --catalog $catalog --split test --workers 4 --threads 2 --out runs/v3-baseline-replay.json
.\.venv-win\Scripts\python.exe -m pytest -q
```

For a fresh checkout, download `cwformer-field-v3.pt` from the release and point `$checkpoint` and `$catalog` at the downloaded model and pinned companion catalog. [Inference setup](README.md#run-the-field-v3-decoder)
