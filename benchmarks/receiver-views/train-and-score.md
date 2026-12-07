# Train and evaluate the single receiver

Start with the pinned v3 field catalog, reviewed marks, original receiver I/Q and acoustic checkpoint described in the original benchmark. Complete the twelve-trial run in its published order. Use its development selection as one parent. The wide parent uses the retained 70/30 development minimum of the receiver-wide arm. Both parents continue from their own learned weights. The new receiver initialization reproduces the untrained comparison byte for byte with SHA-256 `8e4a7bbb96319ab3551c06a14395590a8d4d40e355aeeace5ea3ebef58875e8d` on the Windows runtime.

```bash
python -m neural_decoder.rf_pairs --catalog data/morsedecode-cw/corpus.json --recordings "$HOME/MorseDecode/recordings" --split train --out runs/receiver-views/train
python -m neural_decoder.rf_pairs --catalog data/morsedecode-cw/corpus.json --recordings "$HOME/MorseDecode/recordings" --split valid --out runs/receiver-views/valid
python -m neural_decoder.rf_development --catalog data/morsedecode-cw/corpus.json --rf-cache runs/receiver-views/valid --out runs/receiver-views/diagnostic
python -m neural_decoder.init_receiver runs/v3-publication/cwformer-field-v3-single.pt runs/receiver-views/receiver-transfer.pt
bash scripts/train_receiver_views.sh
```

The RF extraction command accepts the native recording directory on the host. On this workstation the original corpus captures are in the Windows home directory under MorseDecode/recordings. New local captures are in Documents/HDSDR. The first RF stage compares four 1,800-update runs with the same seed, field/synthetic mixture, labels and optimizer. The wide and narrow-wide runs see the same pitch distribution. The narrow RF run retains its usual pitch range. The control continues training on the earlier mixture.

Prepare the train and valid partitions of each finalized local capture with the hash and original filename in its survey. The first anonymous independent training read uses twelve evenly spaced source-time strata in `review_new.py`. A second pack covers the other 189 training channels on the 20 m original. When the same keyed transmission is audible in two simultaneous settings, retain the copy closest to the tuned receiver center and log each excluded source mark. Read the validation channels independently of teacher output. The commands below show the 20 m case. The 40 m commands use the corresponding capture and paths.

```bash
python benchmarks/receiver-views/survey_new_captures.py --split train --out runs/new-20m/train
python benchmarks/receiver-views/survey_new_captures.py --split valid --out runs/new-20m/valid
python benchmarks/receiver-views/review_new.py --partition runs/new-20m/train --out runs/new-20m/review-train
python benchmarks/receiver-views/review_new.py --partition runs/new-20m/train --out runs/new-20m/review-remaining --remaining
python -m neural_decoder.session_training --train runs/new-20m/train --checkpoint runs/v3-publication/cwformer-field-v3-single.pt --out runs/new-20m/train/training.json
python benchmarks/receiver-views/reference.py --root runs/new-20m/train --train-ids runs/new-20m/review-train/channels.json --reads benchmarks/receiver-views/new-20m-train-reads.json.gz --out benchmarks/receiver-views/new-20m-train.json
python benchmarks/receiver-views/reference.py --root runs/new-20m/train --train-ids runs/new-20m/review-remaining/channels.json --reads benchmarks/receiver-views/new-20m-remaining-reads.json.gz --out benchmarks/receiver-views/new-20m-remaining.json
python benchmarks/receiver-views/reference.py --root runs/new-20m/valid --reads benchmarks/receiver-views/new-20m-valid-reads.json.gz --out benchmarks/receiver-views/new-20m-valid.json
python -m neural_decoder.reviewed_training --train runs/new-20m/train --reference benchmarks/receiver-views/new-20m-train.json benchmarks/receiver-views/new-20m-remaining.json --out runs/new-20m/train/reviewed-training.json
```

The first 3,193.056 seconds of the new 20 m original yielded 213 receiver windows and 9,579.168 channel-seconds. The two acoustic teacher views agreed at the prescribed confidence on 301 crops containing 2,515 characters and 1,867.672 channel-seconds. Another 104 crops totaling 739.606 seconds produced empty copy in both views and supply candidate receiver backgrounds. Literal acoustic reads replace overlapping pseudo-labels. The final quarter contains 1,084.352 seconds at 75 receiver settings across 25 consecutive source windows. The two readers agreed on 1,645 literal characters and 1,391 keyed endings. Five switches had an agreed incoming prefix in a continuous scored passage. See the survey and exclusion ledger for unresolved coverage.

Run the four 2,700-update adaptation arms on ROCm. Both architecture parents compare continuation on the existing data with continuation that adds the new captures. Every arm uses the same seed, cosine learning-rate schedule, 75-step warmup, EMA, evaluation frequency and number of optimizer updates. Each evaluates its retained and final EMA on all development cohorts. In local arms, 56% of hybrid batches can draw time-reserved local examples. Sample sources uniformly and prefer independently reviewed text when it fits. Paired receiver views teach the noisy input from a time-aligned narrow view. An off-center reviewed symbol uses the wide view on both sides to preserve the sender.

The separate contest study sampled 147 training windows from five events and eight validation windows from the sixth. In 6,975 seconds of audio, the independent readers agreed on 9,197 keyed characters and 124 directed three-symbol handoffs. Training had 8,744 keyed characters and 120 switches. Splitting long verified passages produced 1,530 training crops and 10,168 displayed characters. The IARU development event supplied 522 displayed characters, 453 keyed symbols and four handoffs. Install an `unrar` command to reconstruct the four source archives or provide the six verified native MP3s under their source IDs. [Event sampling and selection](contest-study.md)

Alongside the edit-aligned incoming-prefix accuracy, replay all eight original field windows in full. The receiver starts once per window and hears all 572.7505 seconds, including untranscribed activity between scored passages. For each of the same 55 switches, look for the first contiguous three-symbol incoming copy in the immutable output. Each symbol must appear from zero through less than 800 ms after its own verified final mark. Compare this timed hit count with the identical calculation on the individually scored passages. This measurement preserves the preceding receiver state even across gaps where the reference text is unknown.

The 20 m training readers independently inspected all 213 receiver windows. Adjudication yielded 925 labeled training crops with 3,508 literal characters in 2,684.3 channel-seconds. Eleven disjoint pseudo-labeled crops with 58 characters remained. The 45 independently confirmed negative intervals span 211.2 seconds.

The long 40 m original has 5,970.240 seconds of native I/Q. Its held-back final quarter contains 34 consecutive source windows and 102 receiver settings. Use the Windows recording path or its WSL mount for `CAPTURE_40`. Both acoustic readers receive every anonymous channel in each partition.

The two reads covered all 297 training settings. Their agreement yields 1,837 training crops with 5,973 displayed characters in 4,266.614 channel-seconds. Another 22 disjoint two-view pseudo-labels supply 194 characters. The readers verified 816 negative intervals totaling 804.007 seconds. The reserved quarter supplies 2,565 displayed characters and 2,061 keyed symbols in 873 cases, including 184 negative intervals. The two readers agreed on one training handoff and no complete incoming validation prefixes on this original. The five-session final retains 55 jointly verified handoffs.

```bash
CAPTURE_40=/mnt/c/Users/c10ha/Documents/HDSDR/HDSDR_20261207_002831Z_7040kHz_RF.wav
SHA_40=5fead3790d9aa054a4e4298a5147d00f461cb485998aa39af3875ff1c4f3a6e9
for part in train valid; do
    python benchmarks/receiver-views/survey_new_captures.py --split "$part" --capture "$CAPTURE_40" --source-sha256 "$SHA_40" --out "runs/new-40m/$part"
done
python -m neural_decoder.session_training --train runs/new-40m/train --checkpoint runs/v3-publication/cwformer-field-v3-single.pt --out runs/new-40m/train/training.json
python benchmarks/receiver-views/reference.py --root runs/new-40m/train --all-training --reads benchmarks/receiver-views/new-40m-train-reads.json.gz --out benchmarks/receiver-views/new-40m-train.json
python benchmarks/receiver-views/reference.py --root runs/new-40m/valid --reads benchmarks/receiver-views/new-40m-valid-reads.json.gz --out benchmarks/receiver-views/new-40m-valid.json
python -m neural_decoder.reviewed_training --train runs/new-40m/train --reference benchmarks/receiver-views/new-40m-train.json --out runs/new-40m/train/reviewed-training.json
```

Every fourth adaptation update also trains on four paired audio windows using confident soft acoustic targets from the released single network. Smooth out short 40–100 ms intervals in the student features. Weight confident nonblank decisions more heavily than the background. Local arms sweep shuffled, disjoint windows over the complete train portion of every surveyed channel, including material without a trusted transcript. Controls use the same objective on original training RF. A fifth audio window targets the CTC blank on independently confirmed non-CW reception in the local arms. Controls use recorded receiver noise with continuous modulated tones. On the fresh 20 m development recording the released network emitted spurious text on five of six continuous modulated-carrier channels. The deployed model contains one copy of the selected acoustic encoder and one greedy CTC output. [Noisy student acoustic training](https://www.isca-archive.org/interspeech_2020/park20d_interspeech.pdf)

```bash
bash scripts/train_local_adaptation.sh
bash scripts/train_local_adaptation.sh twenty-phase twenty-magnitude
python benchmarks/receiver-views/prepare_replication.py --contests --out runs/receiver-views/contests
python benchmarks/receiver-views/reference.py --contests --root runs/receiver-views/contests --reads benchmarks/receiver-views/contest-reads.json.gz --out benchmarks/receiver-views/contest-reference.json
python benchmarks/receiver-views/contest_examples.py --reference benchmarks/receiver-views/contest-reference.json
bash scripts/train_contest_adaptation.sh
python -m neural_decoder.select_receiver --out runs/receiver-views/selection-base.json
python -m neural_decoder.select_contests
python -m neural_decoder.calibrate_startup --selection runs/receiver-views/selection.json --out runs/receiver-views/selection.json
python -m neural_decoder.package_field runs/receiver-views/selection.json runs/receiver-views/final/cwformer-field-greedy.pt
python benchmarks/receiver-views/freeze.py --selection runs/receiver-views/selection.json --checkpoint runs/receiver-views/final/cwformer-field-greedy.pt --out runs/receiver-views/final/frozen
python benchmarks/receiver-views/replay.py --checkpoint runs/receiver-views/final/cwformer-field-greedy.pt
```

Run selection and final replay with the pinned CPU runtime on the workstation. Commit and publish the new checkpoint/manifest locks before first running the final replay. The machine-readable reports retain every reference character, substitution, deletion and EOF-only emission along with each source-time window. The 20 m historical regression includes all 1,174 legacy clips. [Frozen independent references](replication-reference.md)

