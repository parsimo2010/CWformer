# Development comparison of receiver startup

The released acoustic model learned from field crops with 160 ms of zero prehistory. The v3 WAV entry point supplies that history. Its microphone entry point initializes with zero samples. The new receiver initially used the microphone convention for every source. Comparing this baseline against the published 20 m headline changes both the search and the startup convention.

Before scoring any independent session, compare exactly two deployable initial states. Supply either 0 or 160 ms of zero audio once when opening a physical input stream. Both options process the same 120 ms source blocks. All model computation for initialization, and the effect on the first output block, counts toward RTF and latency. Keep every real sample and preserve state through every change of sender.

First run both states with the original single acoustic network on development. Repeat on the acoustic winner selected by the original 70/30 rule. For the selected network, choose the initial state with the lower 0.70 weighted natural plus 0.30 weighted stress streaming CER, then lower natural CER, then zero prehistory. Publish both development scores and freeze the chosen value inside the single checkpoint before testing. Use the identical state for WAV, PCM, microphone, unpaced and 1× playback. The original prehistory experiment and initial 20 m regression remain part of the record.

The 20 m regression prompted this comparison after its historical benchmark conventions had already been documented. It is an exposed regression set. The three independent archive sessions have produced no candidate predictions at the time of this amendment. Their reference hashes, audio, intervals, thresholds and scorer are unchanged.
