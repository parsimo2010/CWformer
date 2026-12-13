# Experiments on weak signals and omitted spaces

The [development errors](edit-study.md) motivate two comparisons. Keep one acoustic model, the same greedy CTC decode, the development selection formula and the initial startup study. All of the following changes are confined to training. No marks, carrier frequency or letter candidates enter the inference interface.

## Space supervision

For the reference and up to four changes to **internal** spacing, calculate CTC negative log likelihood by summing over alignments. Keep every keyed token, the two edge spaces and all other spaces fixed. Alternate removal of an existing space with insertion where no space exists, sampling without replacement. Skip impossible lengths and use only the valid frames. Add the mean softplus of half the correct NLL minus half the changed NLL. This encourages better separation of two word segmentations without prescribing a fixed delay for spaces. Apply only on fully labeled examples. Use a paired ordinary-loss control.

## Carrier evidence

Bind each eligible survey clip to its verified timing guide and PCM. Add receiver noise on a seeded fraction of clips above 5 dB in 250 Hz. Estimate the keyed level from the median power at mark centers. Apply fresh band-limited receiver backgrounds at target-to-added-noise ratios between −3.5 and 9 dB up to 30 WPM or 1.5 to 9 dB for faster sending or unknown speed. Existing RF noise and interference remain present. Keep its keying, underlying audio gain changes and exact number of samples. The weakest real signals remain unmodified by this operation.

At training time reuse the single carrier encoder's internal activation. Directly supervise the keying state every 10 ms within the known passage and the translated pitch distribution during key-down. Use a 17 Hz Gaussian pitch target, and add 18% of its cross-entropy to binary keying loss before applying the configured auxiliary weight. No extra branch, model or postprocessor is used at deployment.

Use separate deterministic random streams per objective. Record actual weights, seed, added-noise counts, arm and parent and report tradeoffs against unmodified training. The candidate list is fixed only at final development selection.
