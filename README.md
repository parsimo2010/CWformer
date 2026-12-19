# CWformer

**[Open the live decoder in Chrome](https://parsimo2010.github.io/CWformer/)** · [Phone testing and ONNX setup](docs/web.md) · [Evaluate recordings](docs/evaluation.md)

Choose **Try sample** to check the decoder without granting microphone access. Field v5 runs locally in a Web Worker using ONNX Runtime Web and WebAssembly. The initial download is about 50 MB.

CWformer copies a CW station from receiver audio and emits text while the operator is sending. Field v5 uses one wideband acoustic Conformer with greedy CTC. It accepts native-rate receiver audio from files, sound devices and PCM pipes.

## Run the field v5 receiver

Download the standalone ZIP and run the following commands in a Python 3.12 environment. The measured workstation used Python 3.12.10. The ZIP contains the acoustic weights, streaming implementation and dependency versions.

```bash
gh release download v0.5.0 -R parsimo2010/CWformer -p cwformer-field-greedy-standalone.zip
python -m zipfile -e cwformer-field-greedy-standalone.zip cwformer-receiver
cd cwformer-receiver
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m neural_decoder.greedy_receiver cwformer-field-greedy.pt --wav recording.wav
```

For a live sound input, install `sounddevice` and use `--device` or `--device INDEX`. The receiver also accepts `--stdin-rate HZ` for signed 16-bit little-endian mono PCM.

Field v5 reduced character error from **4.72% to 3.75%** on 362 natural validation clips and from **6.79% to 4.56%** on the reused received-only test. On three newly held-out recordings it scored **49 edits in 1,529 characters (3.20%)**. The paired comparison counts verified CW and allows one extra keyed token at an independently documented partial character. The original scores include quiet passages and every insertion.

[Release downloads](https://github.com/parsimo2010/CWformer/releases/tag/v0.5.0) · [Accuracy, timing and limitations](docs/field5-results.md) · [All matched benchmarks](benchmarks/field5/workstation/receiver-results.md) · [Training and reproduction](benchmarks/field5/README.md)

## Field v4 historical results

On the locked received-only corpus, the receiver scored **66 edits / 942 display characters (7.01% CER)**. Workstation RTF was **0.188** and p95 final-mark-to-permanent-character latency was **335 ms** for 607 in-stream correct keys. It scored **9.71%** on all 1,174 published 20 m clips, down from 10.48% with released greedy v3. A separate five-session contest and club benchmark including local sidetones scored 31.55% CER. [Full results and timing coverage](docs/field-greedy-results.md) · [Benchmark reproduction](benchmarks/greedy-risk/reproduce.md) · [Release downloads](https://github.com/parsimo2010/CWformer/releases/tag/v0.4.0)

## Run the field v3 decoder

Use Python 3.11 or later in a checkout of this repository. Install CPU or GPU PyTorch for your machine. Live inference runs on the CPU. The release checkpoint includes the selected text-decoding settings.

```bash
python -m pip install torch numpy scipy soundfile sounddevice
gh release download v0.3.0 -R parsimo2010/CWformer -p cwformer-field-v3.pt
python -m neural_decoder.listen_field cwformer-field-v3.pt --wav recording.wav
python -m neural_decoder.listen_field cwformer-field-v3.pt --device
```

Use `--device N` and `--channel N` to select the receiver input. For raw mono signed 16-bit little-endian PCM use `--stdin --input-rate 48000` with the actual input rate. Use `--beam 1` for greedy decoding. [Download the weights](https://github.com/parsimo2010/CWformer/releases/tag/v0.3.0) · [Accuracy, difficult conditions and latency](docs/field-v3-results.md) · [Architecture, training and reproduction](docs/field-v3-design.md).

The v3 evaluation includes continuous multi-sender sessions with near-identical pitch and speed, abrupt changes, and an adjacent keyed station. The listening set contains mono WAVs, literal references and the start and end of each turn. [Download the handoff listening set](https://github.com/parsimo2010/CWformer/releases/download/v0.3.0/cwformer-handoff-samples.zip).

## Earlier ONNX decoder

The following sections describe the v0.2.0 ONNX model and its original synthetic training pipeline. The first real-corpus adaptation is documented in the [earlier field results](docs/field-results.md).

## How It Works

Audio is processed causally: each frame only sees past context, never the future. During inference, model state (KV caches and convolution buffers) carries forward between processing chunks, so there are no windows to stitch together. The model is trained so that characters sharing element prefixes (E=`.`, I=`..`, S=`...`, H=`....`, 5=`.....`) are held until the inter-character space is confirmed, ensuring that only correct decodes are emitted.

```
Audio (16 kHz mono)
  → Incremental log-mel spectrogram (40 bins, 25ms/10ms)
  → Causal ConvSubsampling (2× time reduction → 50 fps)
  → 12× Causal Conformer blocks (d=256, 4 heads, conv kernel=63)
  → CTC head → greedy decode
  → Text
```

## Running the decoder (ONNX release)

This path uses the pre-trained ONNX model. It runs on a Raspberry Pi 5, a laptop, or anything with Python 3.10+.

### 1. Download and unpack v0.2.0

```bash
mkdir -p ~/cwformer && cd ~/cwformer
curl -L -o cwformer-onnx.zip https://github.com/parsimo2010/CWformer/releases/download/v0.2.0/cwformer-onnx.zip
unzip -o cwformer-onnx.zip
```

This URL pins the earlier ONNX release.

### 2. Run the install script

```bash
./install.sh
```

On Raspberry Pi OS (Bookworm) or Debian/Ubuntu this installs the required apt packages (`python3-venv`, `python3-dev`, `libsndfile1`, `libportaudio2`), creates a self-contained Python venv at `./venv`, and installs the runtime pip deps from `requirements-deploy.txt` (`numpy`, `soundfile`, `onnxruntime`, `sounddevice`, `scipy`). No PyTorch needed.

### 3. Decode

Activate the venv, then pick a mode:

```bash
source venv/bin/activate
```

**Streaming from a USB sound card.** Find the device index, then start decoding:

```bash
python inference_onnx.py --model cwformer_streaming_int8.onnx --list-devices
python inference_onnx.py --model cwformer_streaming_int8.onnx --device 2
```

Omit the index to use the system default input:

```bash
python inference_onnx.py --model cwformer_streaming_int8.onnx --device
```

**Streaming from stdin.** Useful for chaining with `arecord`, `sox`, `rtl_fm`, or any tool that produces raw PCM:

```bash
arecord -D hw:1,0 -f S16_LE -r 16000 -c 1 -t raw | \
  python inference_onnx.py --model cwformer_streaming_int8.onnx --stdin
```

**Decoding a WAV file.**

```bash
python inference_onnx.py --model cwformer_streaming_int8.onnx --input recording.wav
```

**Using the FP32 model** (slightly more accurate, slower on CPU):

```bash
python inference_onnx.py --model cwformer_streaming_fp32.onnx --input recording.wav
```

## Training your own model

You need a machine with a CUDA-capable GPU and the cloned repo. AMD GPUs work via ROCm but are not speed-optimized or fully tested.

### 1. Clone and set up the venv

```bash
git clone https://github.com/parsimo2010/CWformer.git
cd CWformer
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-train.txt
```

`requirements-train.txt` lists `torch`, `torchaudio`, `numpy`, `scipy`, `soundfile`, `tqdm`, `onnx`, `onnxruntime`. If you need a particular PyTorch variant (CUDA version, ROCm, CPU-only), install that first with the command from [pytorch.org](https://pytorch.org/get-started/locally/) and then run the `-r requirements-train.txt` step — pip will keep your existing torch install.

### 2. Train through the curriculum

Training uses synthetic Morse audio generated on the fly — no dataset download is needed. The three-stage curriculum adds progressively harder conditions (lower SNR, wider WPM range, more augmentations). You may want to stop early on the clean and moderate stages once validation loss plateaus.

**Multi-fist training** (moderate / full stages). Each sample is composed of 1–4 sequential operator segments separated by silent gaps, with one shared noise floor / AGC / bandpass (one radio listening to multiple ops). Adjacent segments are deliberately biased toward similarity so the model learns to discriminate operators by their fist alone — 35% of the time the next sender's pitch falls inside the same mel bin (0–10 Hz contrast), 30% of the time their WPM matches within 1, and 50% of the time they use the same key type. The gap between segments is short-biased so the model learns to release context fast. This directly attacks the streaming state-drift failure mode where the KV cache locks onto one signal and ignores subsequent operators on the same band. Moderate runs at 40% multi-segment; full ramps to 60% plus a small dose (5%) of letter-by-letter alternation inside the same mel bin. Clean stays single-operator.

Because moderate and full samples can run up to 90 seconds (multiple senders + gaps), pass `--max-audio-sec 90` on those stages.

**Recommended: one auto-curriculum command** that walks all three stages, advancing on CER plateau:

```bash
python -m neural_decoder.train_cwformer --scenario clean --auto-curriculum \
  --max-audio-sec 90 --ckpt-dir checkpoints_curriculum
```

This is the single command for a complete run. Total budget defaults to 650 epochs split 25 / 30 / 45% across clean / moderate / full; each stage exits early on CER plateau and saves `best_model_<stage>.pt` at the transition. Final outputs are `best_model.pt` (best CER overall) and `best_model_full.pt` (full-stage plateau snapshot).

**Manual stage-by-stage** (if you want full control or to resume from a specific stage):

```bash
# Stage 1 — clean (high SNR, moderate speeds, single-operator)
python -m neural_decoder.train_cwformer --scenario clean \
  --ckpt-dir checkpoints_clean

# Stage 2 — moderate (lower SNR, timing variance, QRM, 40% multi-segment)
python -m neural_decoder.train_cwformer --scenario moderate \
  --checkpoint checkpoints_clean/best_model.pt \
  --max-audio-sec 90 --ckpt-dir checkpoints_moderate

# Stage 3 — full (all augmentations, 60% multi-segment, 5% letter-alt)
python -m neural_decoder.train_cwformer --scenario full \
  --checkpoint checkpoints_moderate/best_model.pt \
  --max-audio-sec 90 --ckpt-dir checkpoints_full
```

### 3. Export to ONNX for deployment

```bash
python quantize_cwformer.py --checkpoint checkpoints_full/best_model.pt --output-dir deploy/
```

This produces `cwformer_streaming_fp32.onnx`, `cwformer_streaming_int8.onnx`, `mel_config.json`, `mel_basis.npy`, and `mel_window.npy` in the `deploy/` directory.

### 4. Benchmark

```bash
python benchmark_cwformer.py --checkpoint checkpoints_full/best_model.pt --csv results.csv
```

Or run the random-parameter sweep across the full augmentation distribution:

```bash
python benchmark_random_sweep.py --checkpoint checkpoints_full/best_model.pt --n 5000
```

## Project Structure

```
CWformer/
├── config.py                    # MorseConfig, TrainingConfig
├── vocab.py                     # CTC vocabulary (52 classes)
├── metrics.py                   # Shared Levenshtein / CER helpers
├── morse_table.py               # ITU Morse code table + binary trie
├── morse_generator.py           # Synthetic training data generation
├── qso_corpus.py                # Realistic ham radio QSO text corpus
├── quantize_cwformer.py         # ONNX export + INT8 quantization
├── benchmark_cwformer.py        # Structured SNR×WPM×key benchmark
├── benchmark_random_sweep.py    # Random parameter sweep benchmark
├── requirements-deploy.txt      # Runtime deps for ONNX inference
├── requirements-train.txt       # Training deps (torch + torchaudio)
├── install.sh                   # Raspberry Pi / Debian install script (bundled in the ONNX release zip)
│
├── neural_decoder/
│   ├── cwformer.py              # CW-Former model (forward + forward_streaming)
│   ├── conformer.py             # Causal Conformer blocks (attention, conv, state)
│   ├── mel_frontend.py          # Mel spectrogram (batch + streaming)
│   ├── rope.py                  # Rotary Position Embeddings
│   ├── dataset_audio.py         # Streaming IterableDataset
│   ├── train_cwformer.py        # Training loop (curriculum learning)
│   └── inference_cwformer.py    # CWFormerStreamingDecoder
│
├── deploy/
│   └── inference_onnx.py        # ONNX Runtime streaming inference
│
├── tests/
│   ├── test_streaming_equivalence.py   # forward vs forward_streaming diff
│   └── diagnostic/                      # Ad-hoc PyTorch-vs-ONNX diff tools
│
└── recordings/                  # Real HF band noise recordings for augmentation
```

## Regression checks

[CPU CI](.github/workflows/streaming.yml) runs on pushes and pull requests. It imports the diagnostics, builds a deterministic checkpoint, checks full versus streaming inference and exercises silence resets, chunk boundaries, finalization, ONNX export and deployed sample copy. It requires no training run or release download.

## Authorship

The code in this repository was primarily written by [Claude Code](https://claude.ai/claude-code) (Anthropic), with architecture design, domain expertise, and direction from [Harris Butler](https://github.com/parsimo2010) (parsimo2010).

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
