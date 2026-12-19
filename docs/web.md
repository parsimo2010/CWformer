# CWformer in Chrome and ONNX Runtime

[Open CWformer](https://parsimo2010.github.io/CWformer/) and tap **Try sample**. The 9.78 s synthetic recording sends `CQ CQ DE W1AW K` at 20 WPM and 640 Hz. File and sample decoding run as fast as the device allows. **Start listening** asks for microphone permission over HTTPS. Use **Stop** to release the microphone and flush the last symbols. Each new source starts a fresh stream. **Clear** clears only displayed text.

Audio stays in the browser. The initial download includes a 34.4 MB model, 0.96 MB startup state and 14.8 MB WebAssembly runtime. Chrome handles decoding and conversion to 8 kHz. Files use the first channel and are decoded into memory, so use shorter files on memory-limited phones. A live microphone uses an AudioWorklet with speech processing requested off. If a phone applies noise reduction anyway, try a line input. The oscilloscope shows peak amplitude over the last 4.8 s. Underlining flags low-confidence symbols. [Confidence measurements](evaluation.md)

## Test a phone

1. Keep Chrome in the foreground. Run the sample twice and check the exact text. Record the phone model, Chrome version, real-time factor (RTF) and block p95.
2. Try a known recording and then listen to a receiver for at least ten minutes. Keep the radio near the microphone without clipping. Check that the timer stays current. The receiver stops if the queue grows beyond about three seconds.
3. RTF below 1 means inference keeps up on average. Block p95 below 120 ms indicates most 120 ms blocks finish in time. RTF is cumulative worker processing time divided by input duration. Block p95 uses the latest 250 blocks. Both exclude loading, device capture, browser resampling, UI work and final flush. Neither measures mark-to-display latency. To measure that, compare an independently timed keyed recording with the screen output.

Desktop Chrome 159 on Windows, including a 360 px viewport and simulated microphone input, decoded the sample correctly. Physical phone and Raspberry Pi performance are unmeasured.

## Run locally

From the repository root, serve `index.html` and `web/` over HTTPS or use `python -m http.server 8000 --bind 127.0.0.1` at [localhost](http://localhost:8000/). Pages publishes the root of `master`. The site uses relative URLs and a single WASM worker thread. No server-side inference or cross-origin isolation is needed. The vendored files come from `onnxruntime-web@1.31.1/dist` with [license](../web/vendor/LICENSE) and [notices](../web/vendor/ThirdPartyNotices).

For Python on a CPU, including 64-bit Raspberry Pi OS where the dependencies are available, use these commands from the checkout.

```bash
python -m pip install numpy scipy soundfile onnxruntime
python -m deploy.field5 web/int8.onnx --wav web/sample.wav
python -m deploy.field5 web/int8.onnx --threads 2 --paced --wav recording.wav
arecord -t raw -f S16_LE -r 48000 -c 1 | python -m deploy.field5 web/int8.onnx --stdin-rate 48000
```

## Export and compare

Use Python 3.12 with CPU PyTorch 2.11.0, ONNX 1.24.0, ONNX Runtime 1.32.0, NumPy, SciPy and SoundFile on the export host. The exporter checks the SHA-256 of the released checkpoint.

```bash
gh release download v0.5.0 -R parsimo2010/CWformer -p cwformer-field-greedy.pt
python -m scripts.export_field5 cwformer-field-greedy.pt runs/export
python -m deploy.field5 runs/export/fp32.onnx --wav web/sample.wav
```

Keep `initial.bin` and `receiver.json` alongside each ONNX file. The graph accepts 1,392 normalized mono samples and advances by 960. Each step computes 12 centered spectra with the original three Hann apertures and produces six log-probability frames. Fixed real DFT matrices avoid complex-valued operators. The startup file holds the first 12 quiet spectral frames of the 160 ms lead-in. Streaming state includes level, receiver-band, carrier, subsampling, convolution and attention histories, plus rotary position. The attention cache caps at 250 frames. The final step adds 320 ms of silence and closes the centered windows. Only valid output frames enter greedy CTC.

The INT8 export uses per-channel signed weights and dynamic activation quantization. Level control, spectral transforms, attention products, convolution, normalization and the spelling and CTC heads remain floating point.

| ONNX export | Size (MB) | RF edits / 1,529 | Received edits / 942 | Transcripts differing from PyTorch, RF / received |
|---|---:|---:|---:|---:|
| FP32 | 81.1 | 49 | 43 | 0 / 0 |
| 48 feedforward projections | 43.8 | 49 | 43 | 1 / 0 |
| 72 feedforward and attention projections | 34.4 | 49 | 43 | 0 / 0 |

These are regression measurements on the 322 and 155 verified cases from the [release comparison](field5-results.md). Greedy display text includes spaces and normalizes prosigns. No edge adjustment was needed for these outputs. The Windows single-thread INT8 replay of the RF set used 0.070 RTF with file reads, resampling, startup and finalization, excluding the one-time session load. These timings do not predict mobile performance.

See [evaluation commands](evaluation.md) for the manifest and comparison protocol. To update the site, copy the selected `int8.onnx`, `initial.bin` and `receiver.json` together into `web/` and rerun the tests before pushing.
