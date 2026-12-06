# Field-trained streaming CWformer

[Measured results and recommended live command](field-results.md) · [Next session handoff and corpus setup](field-handoff.md).

## Why this base

CWformer (`ef6ac7c`) has the strongest **streaming architecture** of the three repositories. Its causal Conformer reuses attention and convolution state and emits symbols without revising a stitched transcript. The latest code also has sliding-window attention, handoff-oriented augmentation, an ONNX export and a portable UI. That does not mean its April release was the most accurate on the new field recordings.

| Source | What carries forward | What stays an experiment |
|---|---|---|
| MorseNeural (`dad63c9`) | 5 ms input hop and 10 ms CTC cadence in the compact profile. A small causal model is worth testing for fast keying and edge deployment. | The released frontend spans more spectrum than this CW-only task needs. Synthetic broadband noise injection did not fix the release's empty outputs on this validation split. |
| CWNet (`afdee4e`) | QSO and random-text replay, real receiver noise simulation inherited by CWformer, and prefix beam decoding as an option. | The old bidirectional model and overlapping-window stitching cannot match the latency or state behavior of causal streaming. Dictionary and callsign bonuses are not enabled because the objective is literal RF copy. |
| CWformer (`ef6ac7c`) | Causal encoder, incremental state, 12-layer release weights for warm start, realistic keyer and propagation simulation. | The release's unbounded accumulated logits, long default chunks and historical cache settings are not the new defaults. |

The new pipeline corrects the second convolution's state for single-output chunks and uses the same local attention window for training and streaming. Eager rotary position state stays bounded on long runs. The decoder supports 120 ms processing blocks by default, plain greedy decisions or an acoustic prefix beam, and native-rate WAV, microphone or PCM stdin. WAV input is resampled with a polyphase antialiasing filter. No whole-file automatic gain normalization is used for field training or new inference.

## Audio, training and benchmark contract

- `warm` preserves the pretrained 16 kHz narrowband log-mel frontend (25 ms window, 10 ms hop, 20 ms output cadence). The source recordings remain native mono 8 kHz PCM. Upsampling here preserves checkpoint compatibility, not bandwidth.
- `compact` trains from scratch at 8 kHz. It has a 32 ms narrowband log-mel window, 5 ms hop and 10 ms output cadence with a smaller six-layer encoder. Its longer window concentrates nearby-pitch information while the tighter hop samples changes more often. This is a proposed tradeoff to test, not proof that the new frontend wins.
- Verified PCM is converted to cached features using the same STFT geometry as live inference. Training uses length buckets, BF16 GPU compute, FP32 CTC log probabilities and a native ROCm graph. The warm run mixes predominantly real batches with synthetic replay and gain variation. Replay uses literal QSO and random groups, varied sending and channel impairments, closely offset QRM and occasional carrier/noise-only negatives. It never uses the field benchmark's synthetic derivatives.
- The training catalog is from MorseDecode `278d871`, SHA-256 `646bd6852ede29229e07a4f3c5b8640eadde5bb608c566dc8402c8ae7a5cded7`. All rendered channels and rescans from one original capture hash stay together. Exact duplicate PCM cannot cross partitions. There are 6,198 training clips from 20 captures, 362 validation clips from 11 captures, a later 1,174-clip 20 m capture for testing, and six untouched original holdout clips. The 20 m set is one capture and had previously been used by the MorseDecode project, so it is neither several independent sessions nor a blind test for the classical decoder. The validation recordings adjacent in time are separate captures but may share operators.
- Use micro-averaged CER including spaces and expanded prosigns, symbol error rate and exact clips. Use `field_eval --stream` for per-chunk compute. `latency_eval` separately measures time from a known mark end to emission on exactly copied synthetic clips. Gap interpretation, receiver buffering, and any beam commitment delay matter in addition to compute time.

## Reproduce

On the tested Windows host, WSL 2 Ubuntu 26.04 already had ROCm 7.2.4, ROCDXG 1.2.1 and Windows display driver `32.0.31021.5001`. ROCDXG detection and the WSL library search path had to be enabled in the training process. A real BF16 convolution, attention and CTC backward pass succeeded on the Radeon 8060S `gfx1151`. No display driver, security settings or system packages needed changing.

For machines without an existing bridge, see [AMD's Ryzen WSL and ROCDXG guide](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installryz/wsl/howto_wsl.html). The setup script below assumes `/opt/rocm/bin/rocminfo` and the bridge already exist.

From WSL, in this checkout, with the [local corpus link](field-handoff.md#start-in-cwformer) in place:

```bash
bash scripts/setup_field_rocm.sh
export HSA_ENABLE_DXG_DETECTION=1
export LD_LIBRARY_PATH=/opt/rocm/lib:/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
py="$HOME/.local/share/cw-neural-venv/bin/python"
catalog=data/morsedecode-cw/corpus.json
cache="$HOME/.local/share/cw-field-cache"
gh release download v0.2.0 -R parsimo2010/CWformer -p best_model.pt -D runs/upstream

"$py" -u -m neural_decoder.train_field --catalog "$catalog" --cache "$cache/warm" \
  --out runs/field-rocm --init runs/upstream/best_model.pt --steps 600 \
  --eval-every 50 --save-every 20 --depthwise-nhwc
```

`best.pt` contains inference weights selected on validation only. `last.pt` includes optimizer and RNG state and can be resumed with `--resume runs/field-rocm/last.pt` instead of `--init`. Keep the same seed, run geometry and schedule when resuming an interruption. Use a different output and cache directory for `--profile compact`. The compact starting recipe is `--profile compact --synthetic-warmup 400 --replay 0.35 --lr 0.0005 --warmup 40 --batch 20 --max-frames 6000 --steps 1800`. Do not warm-start it with an incompatible 16 kHz checkpoint.

The validation refinement warmed from `runs/field-rocm/best.pt` with `--steps 650 --eval-every 100 --save-every 50 --replay 0.15 --lr 0.00003 --capture-balance 0.33 --pair-rate 0.18 --seed 20261207 --depthwise-nhwc`. For the compact distillation experiment, first use `python -m neural_decoder.field_teacher --help` to build a train-only posterior cache from the warm model. Then add `--teacher /path/to/cache --teacher-weight 2` to compact training. Neither compact result was competitive with warm in this experiment.

From Windows PowerShell in this checkout, where `.venv-win` has CPU PyTorch, NumPy, SciPy, SoundFile and sounddevice installed:

```powershell
.\.venv-win\Scripts\python.exe -m neural_decoder.listen_field runs/field-rocm/best.pt --wav C:\path\capture.wav
.\.venv-win\Scripts\python.exe -m neural_decoder.listen_field runs/field-rocm/best.pt --device
```

For stdin, feed mono signed 16-bit little-endian PCM at the model's native audio rate (16 kHz for warm, 8 kHz for compact), or supply `--input-rate` for the incoming rate. Live capture uses the device's native rate and the same stateful antialiasing resampler. For benchmark commands, use `python -m neural_decoder.field_eval --help` and `python -m neural_decoder.latency_eval --help`. Accuracy or speed measured in PyTorch should not be reported as an ONNX or Pi deployment measurement.

## What to record next

1. **A new blind evaluation set.** Capture across several receivers and days before tuning on it. Keep whole capture sessions together across train/test. Independently copy the literal keyed text, preserve prosigns and questionable regions, and include both continuous spans and scored crops. Do not select only phrases a decoder copied well.
2. **Much more weakness and overlap, plus negative audio.** Preserve raw I/Q (when practical), original receiver audio, tuned pitch, bandwidth and UTC. Label the intended station and competing station if discernible. Record no-CW spans with adjacent speech, RTTY/digital signals, unkeyed carriers, static crashes, gain pumping, silence, drifting heterodynes and QSB. An extra hour of clean contest exchanges is less useful than diversity in these cases.
3. **Underrepresented sending.** Deliberately capture straight key, bugs, sideswipers and spaced practice, weak ragchews, keyer exchanges above 45 WPM, and long multi-operator handoffs. Preserve clipped or uncertain boundaries as metadata instead of inventing text. Record sent text directly for controlled practice plus genuinely off-air signals that do not share the same operators.
4. **Measure before choosing the next model.** Test compact against warm on speed and field CER. Then ablate a short/long dual-aperture narrowband front end, target-pitch conditioning for in-band QRM, and sample-exact mark timing as an auxiliary synthetic target. The most useful target is a reduction in misses and false copies on a distinct field test, not cleaner synthetic CER alone.
