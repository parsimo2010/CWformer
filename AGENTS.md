# Working on CWformer

## CW survey scope and usage

For decoder improvement, start from the existing catalog. Mask reviewed time and frequency regions on the original recording clock before extracting candidates. Leave other frequencies at the same time eligible. Use one ordinary pass and one broader pass over uncovered regions for weak, irregular and extreme-speed CW. Once useful difficult examples are present, freeze the accepted set and move on to training and matched evaluation.

Do not pursue exhaustive recall, repeated blind audits, extra search variants or parallel paid reviewers by default. A long deadline is a ceiling. If more work could change a decision, state what it would change and the proposed cost limit, then get approval before expanding. Keep logs local, return short summaries and reuse cached predictions. Report remaining gaps. Preserve uncertain or unreviewed status when the review budget ends.

Keep detection and first readings independent of MorseDecode and CWformer predictions. Give reviewers anonymous audio and measured marks. Freeze their literal copies before comparison. Never use a production decoder to seed or resolve a reference.

## Resuming the paused local CW review and archive screen

The Windows workstation's local review work is in `../field5/local-review-database` relative to the CWformer repository. The database and audio are local, outside the Git checkout. Screening uses 16 of 32 logical processors (50% affinity); the live review host stays on the same processors and NemoChonk runs on the GPU. New candidates join a single SQLite priority queue immediately, with common ranking weights for both the original and newly screened candidates. The next request selects the highest-ranked eligible clip. Keep the existing acoustic gates, confidence exclusions, rolling yield cutoff, and blind review protocol.

The work is paused as of 2026-12-20. The completed checkpoint contains 117,376 of 2,315,825 archive windows screened, 5,769 newly screened candidates, and 6,420 pending ranked reviews. The current clip and archive chunk were committed before stopping the workers and local model server. The exact progress is in `corpus.sqlite3`, with live summaries in `full-screen-status.json` and `live-priority-status.json`. These are persistent working files; do not rebuild the database, reset cursors, re-review accepted clips, or recreate the ranked queue.

If returning to local NemoChonk review, run the following in **Windows PowerShell from the CWformer repository**. Verify the stored PIDs in the first command; if a worker is already running, reuse it instead of launching a duplicate. The model should be served at the expected local endpoint before starting review.

```powershell
$reviewDir = (Resolve-Path '../field5/local-review-database').Path
Set-Location $reviewDir
Get-Process -Id (Get-Content full-screen.pid),(Get-Content live-priority.pid) -ErrorAction SilentlyContinue
$launcher = Join-Path $env:USERPROFILE 'Start-NemoChonk.cmd'
if (-not (Get-NetTCPConnection -LocalPort 8080 -State Listen -ErrorAction SilentlyContinue)) {
    Start-Process -FilePath $env:ComSpec -ArgumentList @('/c', ('"{0}"' -f $launcher)) -WindowStyle Hidden
}
# Wait for the local model server to load; review also checks the expected model.
do {
    try { $models = Invoke-RestMethod 'http://127.0.0.1:8080/v1/models' -TimeoutSec 10 }
    catch { $models = $null; Start-Sleep -Seconds 10 }
} until ($models.data)
$models.data | Select-Object id

# Clear only the explicit manual pause markers; preserve an automatic yield-tail stop.
foreach ($name in @('STOP', 'SCREEN-STOP')) {
    if ((Test-Path -LiteralPath $name) -and
        ((Get-Content -LiteralPath $name -Raw).Trim() -eq 'manual pause requested')) {
        Remove-Item -LiteralPath $name
    }
}
$python = (Get-Command python).Source
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$screen = Start-Process -FilePath $python -ArgumentList @('-u','full_screen.py','--workers','16','--cpu-percent','50','--chunk','128') -WorkingDirectory $reviewDir -RedirectStandardOutput "full-screen-$stamp.log" -RedirectStandardError "full-screen-$stamp.err" -WindowStyle Hidden -PassThru
Set-Content full-screen.pid $screen.Id
$review = Start-Process -FilePath $python -ArgumentList @('-u','live_priority_review.py') -WorkingDirectory $reviewDir -RedirectStandardOutput "live-priority-$stamp.log" -RedirectStandardError "live-priority-$stamp.err" -WindowStyle Hidden -PassThru
Set-Content live-priority.pid $review.Id
python status.py
```

Reserve the existing `ranked-review-yield-tail` marker and cutoff in `live-priority-control.json` if the reviewer stopped on low yield. The live runner resumes above that cutoff when stronger candidates appear. A manual pause can be requested by writing `manual pause requested` to both `STOP` and `SCREEN-STOP`. Wait until both stored worker PIDs exit before stopping the specifically identified NemoChonk `loom-serve.exe` process on port 8080 to release GPU memory. Do not terminate an in-flight review. The scanner writes its completion report to `full-screen-report.md` and the current queue can be inspected with `SELECT id, rank FROM live_priority_queue ORDER BY rank DESC, id`.

## Next session: OpenRouter review pilot

The user plans to supply an API key as the `OPENROUTER_API_KEY` environment variable and resume in a future session. The CPU screening and local GPU review are paused. When the user resumes, adapt the existing local review workflow to use the OpenRouter API, starting with a small paid pilot. The GPU can then be used for other projects. Keep the same anonymous acoustic evidence, both images, timing measurements, confidence estimate, original audio provenance, and response schema. The blind reviewer must never receive an attempted transcript. Use fresh independent requests and preserve accepted copies, exclusions, acoustic measurements and raw review attempts in the existing database.

- Read the key from the environment. Do not print, log, store or commit its value. Verify it is present with `if (-not $env:OPENROUTER_API_KEY) { throw 'OPENROUTER_API_KEY is required' }` in PowerShell. Use the OpenAI-compatible endpoint at `https://openrouter.ai/api/v1/chat/completions`.
- First compare a small fixed, independently verified evaluation sample against the existing local review evidence, with reference transcripts withheld from the API prompt. Track CER, unresolved symbols, confidence calibration, elapsed time and paid usage. Estimate actual image and reasoning token costs. Start with Gemini 2.5 Flash Lite and consider Qwen3.7 Flash or a more capable model if pilot accuracy warrants it. Set an initial pilot spending limit of $10; confirm the budget before expanding beyond the pilot. Check live model availability, vision support and prices at the start of the next session.
- Preserve a single live ranked SQLite queue and the existing low-yield policy. Implement concurrent request claiming and atomic result storage with durable provenance and actual token/cost logging. Use a modest initial concurrency and ramp toward 10?20 simultaneous requests subject to provider rate limits, retry transient failures with backoff, and let in-flight requests finish when paused. Review only pending candidate IDs; validation results stay separate from training labels. Keep CPU screening resumable as described above, with the user-authorized 50% processor budget.
- As of 2026-12-20, 428 prior local reviews averaged about 3,000 input and 1,074 output tokens. At the then-listed OpenRouter rates, the current 6,420-candidate queue would cost roughly $1.50 with [Qwen3.7 Flash](https://openrouter.ai/qwen/qwen3.7-flash), $4.70 with [Gemini 2.5 Flash Lite](https://openrouter.ai/google/gemini-2.5-flash-lite), or $23 with [Gemini 2.5 Flash](https://openrouter.ai/google/gemini-2.5-flash). A hypothetical 100,000 candidates would cost approximately $23, $73 or $359 respectively, before fees and provider-dependent tokenization or additional reasoning. The number of future candidates remains unknown.
- At 10?20 concurrent requests, the current queue might take 1?3 hours. A hypothetical 100,000 requests might take 12?48 hours; screening and review together might take 2?3 days, compared with approximately 17?20 days of local GPU reviews under the earlier discovery-rate projection. Measure pilot throughput before extrapolating. [OpenRouter pricing and rate limits](https://openrouter.ai/pricing)

## Completed in this session

- [x] Exported the v5 streaming ONNX model with selective INT8 quantization and persistent state; evaluated it on desktop and deployed the WASM receiver with microphone and file input at [CWformer GitHub Pages](https://parsimo2010.github.io/CWformer/). Physical device tests remain listed below.
- [x] Added CPU streaming CI, RF evaluation tools, Pi 5 soak-test tooling and a blind operator comparison workflow.
- [x] Adapted the installed `review-cw` skill to use local NemoChonk with combined blind acoustic evidence, independent confidence estimates, full measurement fields and persistent review records.
- [x] Implemented resumable CPU archive screening, acoustic quality ranking, a single live priority queue, automatic low-yield stopping, and a safe pause/resume procedure. The pause checkpoint is recorded above.

## Future work

- TODO Test whether adding lower-confidence local NemoChonk transcriptions improves robustness to weak signals, irregular fists, fades and interference. Retain the model-estimated confidence, unresolved characters, recording provenance and acoustic evidence. Compare a verified-only baseline with matched-budget training that includes the additional model-labeled clips (for example around 75% estimated confidence); consider confidence-aware sampling, loss weighting and masking uncertain symbols. Treat confidence as uncalibrated until measured. Keep all model-labeled clips in training partitions and use frozen independently verified references for evaluation. Determine the training policy in a later experiment.
- The [streaming v5 export and Chrome receiver](docs/web.md) use selective INT8 and persistent state. TODO Measure sustained single-stream RTF below 1 and paced p95 mark-to-character delay below 800 ms on a physical Raspberry Pi 5. The [previous Pi figures](docs/field5-results.md) are estimates.
- TODO Check microphone accuracy, sustained speed and latency on representative physical Android phones. Desktop Chrome and simulated capture cannot establish phone performance.
- TODO Implement and validate the OpenRouter review pilot described above when the user resumes with an API key. Use only local NemoChonk for ordinary local review and the explicitly authorized API model for the future pilot. No Codex or subagent reviewer and no automatic paid fallback.

CWformer copies the intended Morse station from receiver audio and emits text while the operator is sending. The field v4 receiver descends from `runs/v3-publication/cwformer-field-v3-single.pt` in release `v0.3.0`. It deploys one acoustic network with framewise CTC argmax. On the frozen received-only holdout, it measured 66/942 display edits (7.01% CER), 0.188 single-stream RTF and 335 ms paced p95 final-mark-to-permanent-correct-character delay. Use the Windows CPU with two threads and 120 ms blocks to reproduce those measurements. The Raspberry Pi 5 figure is an estimate relative to this workstation. [Deployment and results](docs/field-greedy-results.md)

Use all 1,174 clips of the published 20 m capture as the historical comparison. Its earlier results informed development. Preserve the capture-isolated natural and stress development partitions for selection and lock independent off-air sessions, literal references and acoustic endpoints before first scoring. Keep the receiver running through confirmed sender switches and report the first three incoming keyed symbols. The initial comparison tested word-gap supervision, measured sender timing and multiscale causal keying context. [Reference protocol and capture inventory](benchmarks/greedy-field/) · [Subsequent frontend and training decisions](benchmarks/receiver-views/design-review.md)

The field v4 historical 20 m score was 874/8,998 (9.71%), compared with 943/8,998 (10.48%) using released greedy v3. The lowest-SNR and high-jitter groups regressed. On the five frozen contest and club recordings, v4 made 313/992 edits and copied all three incoming symbols on 28/55 uninterrupted handoffs. These and the six conversation test dates have now been evaluated. Reserve fresh whole recording sessions before making an independent claim for a subsequent model. [Field results and limits](docs/field-greedy-results.md)

## Frozen receiver

The four completed acoustic studies trained 30 networks for a total of 86,500 optimizer updates. Both of the last two development selections chose the 4,500-update real-context EMA, with 160 ms of initial quiet, as the single receiver. Its deployment checkpoint is `runs/greedy-risk/final/cwformer-field-greedy.pt`, SHA-256 `a288eeadf4aaed74e9969eb0107af83085a79d4b897f14328e63329cee7ca023`. The deployed entry point is `python -m neural_decoder.greedy_receiver CHECKPOINT --wav RECEIVER_AUDIO`. The fourth selection and workstation locks are in [benchmarks/greedy-risk/workstation](benchmarks/greedy-risk/workstation/). Replay the six independent conversation dates, five contest and club dates, registered received-only pool, historical 20 m capture and uninterrupted multi-sender windows. Keep their denominators separate.

The final comparison starts three matched 4,500-update continuations from the 1,500-update wideband crop-control checkpoint. It tests mixed cold/continuous training, uncertain word spaces on the sixteen training conversation dates and direct optimization of displayed-character edits. Select among six fixed snapshots and the continuous-study incumbent on development audio. Commit that choice and the configuration before scoring either independent five- or six-session set. Replay both, the initial three archival receptions and the published 20 m regression with the selected single network. [Registered comparison](benchmarks/greedy-risk/protocol.md) · [Reproduction commands](benchmarks/greedy-risk/reproduce.md)

The wider receiver experiment recovers synchronized real RF views, compares a three-band frontend with the released narrow frontend, and adapts to the new 20 m and 40 m recordings. Keep the last quarter of each new original for development, with a one-minute separation from training. Independent readers establish keyed text and mark ends. Five separate public reception dates supply the additional final benchmark. Preserve the complete historical 20 m regression. [Selection and recording protocol](benchmarks/receiver-views/protocol.md)

Both long local captures are now finalized. They supply 925 reviewed 20 m training crops and 1,837 reviewed 40 m training crops before pseudo-labels. A separate matched adaptation compares five older contest receptions against local-only training, using an entire sixth event for development. Record the original 23-candidate winner and use the registered five-finalist development rule to freeze one receiver before replaying any of the five final sessions. The deployment bundle, all three gates and received-only results must refer to that same checkpoint. [Training commands and partitions](benchmarks/receiver-views/train-and-score.md) · [Cross-station comparison](benchmarks/receiver-views/contest-study.md)

The continuous-context study has its own source register and selection rule. Sixteen conversation dates supply 13,170 jointly transcribed training characters, two later dates supply development data and six earlier dates are reserved for independent confirmation. Compare matched cropped and continuous training with one wide acoustic network. Apply CTC only on reviewed intervals and retain the actual preceding sender as context. Freeze all references and the selected weights before testing the six dates. Report the original five-date benchmark and the published 20 m comparison alongside this result. [Registered experiments](benchmarks/continuous-field/protocol.md) · [Reproduction commands](benchmarks/continuous-field/reproduce.md)

For the greedy goal, compare against **943 edits / 8,998 characters (10.48% CER)** using the released v3 single acoustic weights and the published cropped-WAV startup. The same weights made 1,520 edits (16.89%) with zero prehistory. The difference from 943 to the 809-edit ceiling is 134 edits. Development replay favored 160 ms of quiet initial history on the released weights. Apply the declared development comparison again to the selected weights and initialize only once per physical stream. [Matched greedy measurements](benchmarks/greedy-field/workstation/released-greedy-baseline.json) · [Startup protocol](benchmarks/greedy-field/startup-study.md)

| Measure | Field v3 baseline |
| --- | --- |
| Natural 20 m field test | 922 edits / 8,998 characters (10.25% CER), 741 of 1,174 clips exact. Under 9% requires at most 809 edits, a net reduction of 113. |
| Weak reception and irregular timing | 28.32% CER at or below 5 dB measured SNR. 35.47% CER above 10% element jitter. |
| Continuous sender handoffs | 13.31% whole-session CER across 46 sessions. The first three keyed symbols were exact after 136 of 184 switches. April v0.2.0 scored 41.77% and 93 of 184 on the same audio. |
| Near-real-time operation | Two Windows CPU threads on the Ryzen AI MAX+ 395. Processing took 40.9 ms p95 per 120 ms block, with no misses in 1,723 blocks. The final mark to displayed character took 725 ms p95 across matched characters. |

V3 uses native 8 kHz audio, three spectral windows (14, 25 and 64 ms), a 10 ms hop and 50 output frames per second. Two 12-layer streaming Conformers share the frontend. The default combines the Morse-spelling model (75%) and the carrier/keying model (25%) before a width-five prefix beam with a small neural character prior. Use the bundled search settings to reproduce v3. MorseDecode supplies reviewed audio, an independent baseline and an optional passage decoder. Score the standalone neural path for the proposed goal. [Design and training](docs/field-v3-design.md) · [Measured results](docs/field-v3-results.md) · [Machine-readable metrics](docs/field-v3-metrics.json)

## Development priorities recorded for field v3

1. **Word spacing.** In 170 imperfect field-test clips the entire sequence of non-space characters was correct. Those clips accounted for 231 of the 922 edits. On development recordings, measure inserted and omitted spaces by sender speed, local gap duration and signal strength. Test a word-boundary predictor that uses recent mark and gap lengths, and sample real senders' spacing distributions in the synthetic generator. Keep ordinary spaces in the official CER.
2. **Reacquisition after a handoff.** With abrupt pitch and speed changes, v3 copied 14 of 32 incoming prefixes exactly in the continuous stream. A fresh start on identical incoming audio yielded 31 of 32. Test whether acoustic evidence of a change can shorten the influence of the previous sender. Include similar-pitch senders, uninterrupted single-sender passages and a weaker adjacent station so that breaking into a word gap or switching to interference counts against the candidate.
3. **Weak and uneven copy.** Replay real receiver noise, drifting or fading signals, irregular hand timing and interfering keyed stations. Compare changes under the same training budget and check both field and synthetic validation. Repeat the strongest comparisons with multiple seeds. In the v3 spelling stage, natural validation CER was 5.03% at step 2,100 and 5.44% at step 4,500. A longer schedule is an experiment in its own right.

The existing corpus is sufficient to begin. For new recordings, retain continuous audio, the reference station, source sample boundaries and literal copy with uncertain intervals marked. Assign whole original captures to partitions before extracting clips, changing tempo or mixing noise and stations. Reserve complete new sessions from different operators or receivers for a blind comparison.

## Follow-up after field v4

The published 20 m capture still needs 65 fewer edits to reach under 9%. On the 45 clips combining SNR ≤5 dB with element jitter >10%, field v4 made 126 errors in 246 display characters. In the constant-SNR development control, uniform attenuation changed copy from 20/654 errors at original levels to 78/654 at −36 dB. These are concrete targets for any subsequent training comparison. Preserve the v4 checkpoint and full published regression as baselines. [Measured limits and study comparisons](docs/field-greedy-results.md)

The `experiment/local-carriers` branch has additional independently read 20 m and 40 m training material and three unscored public observing stations. Its locked RF reference contains 1,529 display characters over 322 passages. Keep these stations outside training and selection. Continue using verified natural handoff tests alongside those RF passages. [Sealed RF identities and counts](https://github.com/parsimo2010/CWformer/blob/df4dd4b/benchmarks/local-carriers/rf-reference-lock.json)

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
