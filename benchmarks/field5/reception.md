# Alternate receptions of the original training corpus

The [inventory schedule](inventory-results.md) improved the new validation tails but increased stress errors from 311 to 350. In the 563-character adjacent-station condition the increase was 51 to 74. Nonuniform tempo with noise went from 162 to 173 and added noise alone from 98 to 103. The recovery studies include a direct intervention on original, annotated, training-only WAVs.

Preserve the same original clips sampled in the balanced comparison. Keep the transcript, trailing and leading space tokens, CTC targets, duration and frame grid. Skip artificial concatenations, missing or out-of-range mark guides and very short passages. For each remaining clip selected with probability 0.65, use one of four options.

* Add receiver noise calibrated from the interiors of the original marks (18%).
* Apply [nonuniform tempo](tempo.md) about the real carrier, then add receiver noise (35%).
* Introduce a weaker [competing station](competition.md) from a different original training capture after the first target mark (35%).
* Vary timing first and then introduce the competing signal (12%).

Use a second signal only if the original SNR estimate is at least 1 dB, with a donor from a different capture above 11 dB or at that level. Include additional noise in 28% of successful pairs. When a pair cannot be made, keep the original source and apply the noise condition. For targets already at 5 dB or weaker or lacking an SNR estimate, set additional noise at +4 to +13 dB below estimated mark power in 250 Hz. Otherwise draw the ratio uniformly between −2 and +9 dB. Avoid the largest tempo changes above 37 WPM, and skip tempo changes for unknown or ≥57 WPM. Record the interventions that actually occurred.

Compare a 3,000-step balanced continuation to timing1, using the same initial weights and settings with the additional option `--reception-rate .65`. This is a training-only change. The [selection rule](protocol.md), input clocks and streaming architecture remain unchanged.
