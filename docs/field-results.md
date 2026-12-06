# December 6, 2026 field decoder results

This report covers the earlier 16 kHz adaptation. The subsequent native 8 kHz redesign has a separate [v3 accuracy and latency report](field-v3-results.md).

**Build on CWformer. Keep MorseDecode as the more accurate default on the available field evidence.** CWformer has the best true-streaming architecture of the three neural repositories. On these recordings the released CWNet model initially had better accuracy than the released CWformer. The result justifies choosing CWformer by architecture and retraining it, not by assuming the newer release already decoded better.

## Accuracy

| Decoder | Capture-separated validation, 362 clips | Reserved 20 m capture, 1,174 clips |
|---|---:|---:|
| MorseDecode `278d871`, production baseline | 3.99% | 13.54% |
| April CWNet FP32 ONNX | 27.22% | — |
| April CWformer v0.2.0 FP32 ONNX | 31.89% | — |
| First field-adapted CWformer, greedy, Windows CPU | 6.83% | — |
| Capture-balanced CWformer, greedy, Windows CPU | 6.02% | 15.58% |
| Capture-balanced CWformer, beam width 5, Windows CPU | **5.91%** | **15.50%** |

The shipped MorseNeural v0.1 ONNX asset produced no text on validation, including with its documented receiver-noise injection option. This is a result for that release, not a verdict on its CNN–GRU design. The compact v1 profile's 8 kHz / 10 ms features gave a 2.03M-parameter model against 19.64M in warm. It reached 96.94% CER after 1,800 direct CTC updates and 68.61% after another 800 updates with train-only confidence-weighted distillation. It did not compete with the warm model and was not evaluated on test. The warm trainer finished 600 adaptation updates and 650 capture-balanced refinement updates. Its winning checkpoint is refinement step 600, initialized from adaptation step 500.

The winning beam made 1,395 edits on 8,998 characters in the 20 m capture, compared with 1,218 for MorseDecode. It made fewer edits on 188 clips, more on 334 and tied on 652. On 80 clips, CWformer copied the complete reference and MorseDecode made at least one edit. This includes 22 clips at or below 5 dB SNR and 18 in the 5–10 dB band. MorseDecode still had lower aggregate CER in both bands and in the 14 tagged interference clips. The small 35–45 WPM slice favored CWformer, but contained only three clips. An **oracle** choosing the lower-edit transcript for each clip would have made 698 edits (7.76% CER). That is evidence the two decoders fail differently, not an achieved hybrid result. The six original holdout clips went from 15 to 7 edits on 54 characters. That tiny set does not outweigh the 20 m result. The largest useful weakness to target next was 5–10 dB SNR, where neural CER was 17.72% versus 11.65%. There is only one capture in the larger test, and it was previously used by the MorseDecode project.

## Live operation and measured latency

At 120 ms chunks on Windows CPU, beam mode processed 1,723 chunks from 36 evenly spaced test clips at 26.9 ms p95 compute per chunk, using four PyTorch threads, with no chunk overruns. Streaming produced the same text as batched causal inference on those clips. This measures processing, excluding the acoustic decision delay, file I/O, resampling and final flush.

On the same synthetic mark-end timing cases, greedy and beam both copied 22 of 24 messages exactly in stream. Among the correctly copied messages, p95 end-of-mark-to-emission was 339 ms greedy and 729 ms with beam width 5. Mark-end latency is not a per-character timing measurement from the field corpus. A brief negative smoke test emitted no text on silence, Gaussian noise, or a continuous 705 Hz carrier in noise. Get actual RF negatives and longer continuous captures before relying on that behavior.

Use greedy for interactive copy. Beam width 5 saved just seven edits over greedy on the 20 m test and produced six fewer exact clips. Both are available from the same checkpoint.

```powershell
.\.venv-win\Scripts\python.exe -m sounddevice
.\.venv-win\Scripts\python.exe -m neural_decoder.listen_field runs/field-balanced/best.pt --device
# Add --device N to choose a numbered input, or --beam 5 for the scored beam mode.
```

The frozen comparison is `runs/warm-final/comparison.json`. The chosen checkpoint is `runs/field-balanced/best.pt`, SHA-256 `59d18d703cc75232612be4f56b96147c163327bea0cb0c467ffa69a13b7db57d`. Training logs and checkpoints remain under `runs/` and are not tracked in Git.

## Where to spend the next recording session

Record more separate sessions with weak 5–10 dB copy, competing keyed tones, slow or irregular sending, long fades and extended handoffs. Preserve continuous receiver audio or IQ, the intended station, tuned pitch, filter bandwidth and UTC. Independently copy literal text with uncertain ranges marked. Keep several entire new sessions untouched so the next selection has a true prospective test. The [handoff](field-handoff.md) lays out the next architecture comparison and synthetic-plus-real training experiments.
