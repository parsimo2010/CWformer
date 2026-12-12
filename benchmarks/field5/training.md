# Matched continuations on the wider search

Start the first matched comparison from the single model selected in the [local carrier study](../local-carriers/acoustic-study.md). Use that selection's development rule before beginning these runs. Keep every parent and the v4 acoustic incumbent eligible for the final [field study selection](protocol.md). Use seed 586132, 4,500 updates, AdamW with 0.01 weight decay, 160 updates of linear warm-up, cosine decay from 0.000009 to 15% of peak, BF16 forward during ROCm training, FP32 CTC, gradient norm limit 3, and 0.991 parameter averaging. Save the single averaged network every 1,500 updates. Use the same greedy decoder and full-precision CPU scoring for all candidates. Record the source, parent, vocabulary and training reference hashes with each run.

Keep the original 6,198 training clips in the prior catalog, with capture balancing. Keep covered passages and quiet examples from the reviewed club, conversation and two local training bands including the local-carrier expansion. Combine cold crops and continuous preceding history. For audio with unreviewed neighbors use the existing partial CTC loss. Apply variable floating-point attenuation to 29% of the original real examples before loss. For cached log-power features apply the equivalent power scaling before the log floor. Keep one draw per update, keyed to its seed and update number for paired comparisons.

| Fraction of updates | Base | Measured | Real | Combined |
|---|---|---|---|---|
| 24% | Reviewed history | Same | Same | Same |
| 18% | Prior field | Same | Same | Same |
| 27% | Prior history or field | Same | Resurvey | Resurvey |
| 17% | Existing weak-signal generator | Measured stress | Existing generator | Measured stress |
| 7% | Hybrid recordings | Same | Same | Same |
| 7% | Real character splices | Same | Same | Same |

Use the newly confirmed HDSDR training partition for the initial real comparison. Randomly translate the channel pitch on 66% of draws and attenuate 28%. Preserve key widths, neighboring tone offsets and timestamps. Shuffle once per epoch in duration buckets. Exclude source intervals with earlier CWformer training labels and deduplicate overlapping new views before selection. Never use a validation or test recording as a donor. Include sweeps of the older sources as they are sealed in subsequent training. Exclude every guard interval. The three original receiver noise recordings also receive a complete blind search. A positive reading there requires checking for undesired interfering keying in the training background.

Subsequent trials may increase the fraction of difficult new examples, add expected edit risk to CTC or return to more natural audio for refinement. Use only development evidence to select these experiments. Measure actual coverage by capture and batch type. Continue the new-data schedule sufficiently to cover complete training cycles and examine independent reseeds. Check each final comparison on the same complete development manifest and apply the registered startup calibration once to the winner.
