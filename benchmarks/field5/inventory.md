# A complete pass over the eligible recordings

The earlier sampler chooses with replacement, with a 2,048-feature-frame limit on the original clips. That limit excludes three of the 6,198 original training examples, including a clip with 2,385 frames. For an inventory run, construct a deterministic schedule from all the following sources and record its SHA-256 before training.

* Place the 6,198 original training examples in buckets up to 4,096 frames without splitting the text or repeating a clip. Require CTC feasibility before every update.
* Use each deduplicated training passage from the two earlier local bands, contests and conversation dates. These contribute 2,170, 5,358, 1,530 and 1,580 keyed intervals respectively. Preserve each of the 836 registered quiet regions. Divide long quiet intervals into adjacent sections of at most seven seconds, accounting for every sample. Combine these negatives with keyed examples. For 32% of examples use cold audio. For the others carry one to eight seconds of available prior audio, applying loss only in the reviewed bounds.
* Visit every eligible example from the new blind survey once, following the partition, overlap, checksum and bucket rules in [coverage](coverage.md).
* Add one synthetic, hybrid or spliced update per four real updates, rounding up. Draw 53% measured new senders, 13% earlier measured senders, 20% spliced keys and 14% hybrid. Shuffle the entire schedule with a fixed seed. Use the previous gain augmentation, optimizer, warmup, decay and averaging.

A resumed run must match its original plan digest, input locks, seed and parent. A complete run must account for each original, interval, keyed symbol count, quiet sample, survey source and update by type. Only eligible training data enter these checks. Keep holdout sessions isolated. Score checkpoints using the registered [development rule](protocol.md) and report the actual lineage of the selected weights, including any training comparisons that did not win.
