# Preserve marks when changing training speed

Before starting any of the three final continuations, an audio-only audit found extra pulse edges in 16 of 48 clean tempo transformations using the earlier overlap-add implementation. It can repeat the start or end of a dit when slowing a fast sender. The 48 tests span three carriers, six source speeds and transformations whose resulting speed lies in the generator's 8–55 WPM range. The text, test inputs and measured foreground are independent of the field-test recordings. [Original measurements](tempo-audit.json)

Apply the same repair to all three final training arms. For a prominent carrier, estimate its frequency, demodulate a narrow complex keying envelope, interpolate that envelope to the requested duration and remodulate at the measured carrier. Stretch the residual audio with the preceding overlap-add algorithm and restore its RMS. Preserve the original waveform mixture probabilities, data order, optimization schedule, development selection and final receiver. The original studies continue to use their original waveform transformation.

Run `python benchmarks/greedy-risk/tempo_audit.py --preserve-keying --out benchmarks/greedy-risk/keying-tempo-audit.json` to repeat the receiver-noise, real-carrier and clean mark checks.
