# Continuous receiver study

The original audio is published by IZ4KBW. The source list pins 24 distinct dates, original file identities and PCM playback identities. Six 2017–2019 sessions are sealed for confirmation, sixteen 2020–2023 sessions supply training data, and two 2024–2025 sessions supply development data. The registered sample covers 5,852.952 seconds of training audio, 360 seconds of development audio and 1,080 seconds of confirmation audio. The publisher labelled one AAC/MP4 recording as an MP3. The acquisition utility preserves the downloaded file and produces a floating-point WAV with the native sample rate and channel count for that source. The version of `imageio-ffmpeg` used here was 0.6.0.

From a checkout with the original field corpus, dual-reader source bundles and wide-receiver parent from the preceding study, rebuild the audio and independent references. [Receiver training inputs](../receiver-views/train-and-score.md) · [Sampling and selection protocol](protocol.md)

```powershell
python -m pip install imageio-ffmpeg==0.6.0
python benchmarks/continuous-field/acquire.py --sources benchmarks/continuous-field/sources.json
foreach ($split in 'train','development','confirmation') {
    python benchmarks/receiver-views/reference.py --root "runs/continuous-field/$split" --conversations $split --reads "benchmarks/continuous-field/$split-reads.json.gz" --out "benchmarks/continuous-field/$split.json"
    python benchmarks/continuous-field/turn_reference.py --split $split
}
python benchmarks/continuous-field/freeze.py
```

On the ROCm training environment, run `bash scripts/train_continuous.sh`. The three arms save fixed EMA weights at 1,500, 3,000 and 4,500 updates. Every update and the accumulated source usage are recorded. Each arm starts from the same retained wideband weights. The cropped and continuous examples share the same native sample grid and following audio. Unknown preceding keying contributes context to the acoustic network. The CTC objective covers the known interval with optional edge spaces. The third arm also learns from measurements of the last dit or dah.

Select on the workstation and freeze the selected acoustic weights. Record and commit the selection, source reference lock and resulting configuration locks before invoking the final replay.

```powershell
python -m neural_decoder.select_continuous
python -m neural_decoder.calibrate_startup --selection runs/continuous-field/selection.json --out runs/continuous-field/selection.json
python -m neural_decoder.package_field runs/continuous-field/selection.json runs/continuous-field/final/cwformer-field-greedy.pt
python benchmarks/continuous-field/freeze.py --checkpoint runs/continuous-field/final/cwformer-field-greedy.pt
python benchmarks/continuous-field/replay.py
```

The replay measures both modes on the six confirmation dates, repeats the original five-date replication with the same frozen receiver, and scores the entire published 20 m regression. Both real multi-sender corpora also run through their complete native windows without a reset at a passage boundary. The output includes timed characters, omissions, substitutions, EOF-only emissions, and the first three characters of incoming transmissions. The published mark audit accompanies the historical regression. [Historical reference audit](../receiver-views/historical-reference.md)

To verify the shipped ZIP independently of the training environment, pass `--verify-python PATH_TO_CLEAN_PYTHON` to `benchmarks/receiver-views/portable.py` when building the package. Install the pinned CPU PyTorch wheel, NumPy, SciPy and SoundFile in that environment. The check compares the versions of Python and the audio/inference runtime, then decodes the same 44.1 kHz test signal through both the file and PCM pipe interfaces from an isolated directory.

Some sender changes have three independently verified incoming characters across a disputed word boundary. A supplementary full-window measure uses each reader's separate handoff annotation, including the observed outgoing final mark, pitch and all constituent marks of the incoming prefix. It checks each of the three permanent emissions against that character's own measured end. These handoffs have their own denominator, with possible overlap with the continuous scored-passage handoffs.

The evidence archive also matches permanent emissions in the entire paced recording to verified characters in temporal order. It matches identical keyed symbols within 800 ms of their measured ends, at most once per emission, and reports unmatched reference characters. Source intervals with unknown text can contain the same symbol, so this count measures time-and-symbol agreement. CER and the permanent-character latency distribution use the complete literal references for the scored passages. Emissions during independently verified quiet are counted after allowing 800 ms for preceding keying.

## Word timing

A third reader measured the silence between keyed groups on the twelve anonymous confirmation windows before any decoder replay. The reader had access to the audio alone. Rebuild the correspondence with either frozen transcript by running `python benchmarks/continuous-field/spacing_audit.py --split confirmation --out benchmarks/continuous-field/confirmation-spacing.json`, substituting `development` for the two development dates. The development audit uses an independent acoustic remeasurement by one of the two original readers.

Among 940 joins inside the six-date confirmation passages, the additional measurement confirmed 643 divisions and contradicted two. Both contradictions were 237–244 ms gaps before a digit or letter in passage `4aadad1b03b3-052321`. The two original readings included a space and the third reader placed both gaps in the shorter mode. Another 282 joins had ambiguous timing, ten lacked matching acoustic endpoints and three crossed carriers or senders. On development audio there were 192 confirmed, 275 ambiguous, four unmatched and one carrier change among 472 joins. [Confirmation audit](confirmation-spacing.json) · [Development audit](development-spacing.json)

The official CER includes all spaces in the frozen references. A supplemental lower bound allows either spacing at independently marked ambiguous joins and counts the minimum possible display edits. For example, the 1,500-update crop-control checkpoint made 139 official development edits in 842 characters. Allowing both divisions at the 275 ambiguous joins reduced its minimum to 94 edits. This comparison measures sensitivity to the reference. It has no role in checkpoint selection or the three gates.
