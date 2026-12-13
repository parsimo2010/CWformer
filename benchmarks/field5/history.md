# Does the source audio around short cuts help?

Independently copied cuts are frequently shorter than one exchange. The receiver state in a live stream may reflect several seconds of an earlier sender or a strong adjacent signal. A cold cut loses that information. Conversely it may be helpful to learn the intended sender first on a clean boundary.

Compare two matched continuations from combined update 3,000. Use the [lower-layer control](lower-layers.md) with multiplier 1.0, the same initial survey inventory through hdsdr-deep, seed 785492 and the same two evaluation steps. In 80% of reviewed batches add two random cuts sampled uniformly from the filtered training inventory. Preserve the original reviewed examples and keep the remaining kinds of batch unchanged. Use a separate deterministic stream for all additional draws.

* In the history condition include 0.5–4 s of preceding real audio limited to the available history in the original blind channel. Use a whole number of 20 ms output hops. Supply up to 240 ms of follow-on audio for the standard partial CTC alignment, padding missing samples with zeros.
* In the control keep the identical crop, length, alignment and gain. Replace both sides with digital silence.

Both use the same partial CTC loss with 180 ms delay, optional edge spaces and no text or boundary assumptions outside the independently read cut. Supervise no unreviewed text. Keep the [development objective](protocol.md), architecture and streaming receiver unchanged.

Build the extra training data with `python -m neural_decoder.survey_context --roots DIR ... --out runs/field5/refine-context --withhold benchmarks/field5/withhold-deep.json --surveys ...`. The roots hold the original find-cw blind WAVs. Supply the same survey directories in the same order as the crop bank. The builder verifies the training partition of the whole channel, the full blind PCM digest and the cut digest before storing only the neighboring signed samples. The index binds the clip order, windows, offsets, training inventory and PCM. Use `--history-bank runs/field5/refine-context --history-rate .80` for both and add `--silence-history` for the control.
