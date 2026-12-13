# Local spectral context before keying decisions

The [paired stress comparison](refinement-results.md) found more substitutions and deletions on longer passages with noise, tempo variation or an adjacent sender. The receiver currently combines three spectral apertures, then uses a causal carrier encoder and a causal Conformer. The longer of the three windows spans 64 ms. There is time in the latency budget to test a bounded amount of additional evidence **before** forming the input to the encoder.

Compare two versions of a single residual convolution on the three spectral views. Place it after gain and receiver band selection. Apply per-frame layer normalization, a 264 to 160 projection, SiLU, a 33-frame convolution in 20 groups, layer normalization, SiLU and a 40-channel projection back to the mel representation. Leave the spectral bins used by the carrier branch untouched. Both versions have exactly the same number of parameters. Initialize the last projection to zero for exact transfer.

| Profile | Available past | Additional wait |
|---|---:|---:|
| receiver-history | 320 ms | 0 ms |
| receiver-aperture | 160 ms | 160 ms |

These times refer to the 10 ms observation clock. Retain the existing 32 ms spectral centering and the same native-rate 120 ms block loop. Wait for every required frame and carry state between blocks, including across all sender changes. The implementation holds up to 16 new spectra and up to 32 projected frames. At EOF or a training crop boundary use zeros in the projected space for unavailable frames. Every valid output reaches the original CTC head once. No delay compensation or revisable display. Count all waits in the permanent output latency.

Start both from [combined step 3,000](matched-results.md) using the [lower-layer control](lower-layers.md) with its original rate, seed 785492, 3,000 updates, two evaluation points and the identical data stream. Use the same initial weights for both context layers. Train the new parameters at 24 times the trunk learning rate, with one shared gradient norm limit and the same EMA. Add `--mark-context history` or `--mark-context aperture` and `--mark-rate 24` to the control. Compare both against the unmodified control on the [registered objective](protocol.md). A repeat on the later inventory parent is possible with a separate seed and the corresponding matched control. This comparison keeps single-network FP32 greedy inference.
