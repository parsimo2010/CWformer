# Changes in reception during training

A competing transmitter can hide part of a mark, add a short dit, or split a long key. A shift of one 20 ms output frame is harmless if the character still arrives in time. Compare a training loss on the distribution of possible tokens during a short interval around each frame. Preserve the [existing CTC supervision and development rule](protocol.md).

## Paired recordings

Use only accepted training survey targets. Apply the exact same pitch translation and [local tempo changes](tempo.md) to both versions of each clip. The reference still contains the actual receiver background and any real interference. Give the second version its usual additional noise, [competing station](competition.md), and attenuation. Use the same training acoustic network on both. Disable dropout and gradient recording on the reference pass. Keep the noisy pass in training mode. Discard the reference predictions after that step. No subsequent output depends on a second receiver.

Smooth each distribution with the five weights 1, 4, 6, 4 and 1. Renormalize at the edges using only actual time frames. Sum the KL divergence from the reference to the perturbed version over these frames and divide by the number of supervised symbols. Scale by `--consistency-weight` before adding to the loss. Keep the blank and space channels. Identical probability sequences contribute zero. The calculation permits small alignment changes and penalizes extra emissions during gaps. Large distortions can still yield misleading references. Measure their net benefit on development.

## Controlled comparison

Use the [refinement parent](refinement.md), 3,000 updates and the paired training seed 785622. Compare qrm2 with an otherwise identical continuation adding paired loss at weight 0.10. Both use 0.42 tempo variation, 0.35 added noise, 0.40 competition, 0.10 space weight and peak learning rate 0.000005. Score updates 1,500 and 3,000 under the same registration. Include a further comparison with the 0.06 [carrier objective](objectives.md) if warranted. The outcome determines which perturbations merit a second complete training inventory. Preserve the original single-network streaming implementation throughout.
