# Follow-up after the wider MorseDecode survey

## Spot check and input identity

The first matched arms use the HDSDR-only cut in [training.md](training.md), with the 80,880 original paired clips and no access to subsequent readings. Two additional readers reviewed a stratified sample of 56 training clips independently from anonymous audio, without either initial transcript. Both proposed the same text on every clip, agreeing with the initial reference on 52 of the 56. Four disagreed and ten additional matches had a stated uncertainty. See the MorseDecode [independent review](https://github.com/parsimo2010/MorseDecode/blob/dd25fbc/benchmarks/cw/review/dec12/corroboration.md) and [acoustic evidence](https://github.com/parsimo2010/MorseDecode/tree/dd25fbc/benchmarks/cw/review/dec12/spot). All fourteen affected clips are training only. No development or test reference has changed. This deliberately difficult spot check does not measure a population error rate.

Use the [same exclusions](withhold.json) as the scored database for subsequent inventory and balanced arms. The earlier arms and donors may include these training crops. In the combined HDSDR and historical extension one exclusion already overlapped older training passages, leaving 92,161 eligible new crops. As each additional independent pass is sealed, rebuild the training inventory with its own digest. Every eligible crop is checked by exact PCM hash. Never change the validation cohorts when later training data become available. Use the first survey for the two development tails.

## Run a complete training cycle

Start with the best development parent available after the four matched arms, preserving each checkpoint and its ancestry. Use the [registered full pass](inventory.md). Test the past-only level controller with the lower target. Use a 4,096-frame survey budget, seed 785381, peak learning rate 0.000007 and save an EMA every 4,500 steps including the last update. The following commands assume an installation under `runs/field5` containing the original sealed HDSDR and historical metadata, evidence and training WAVs. Fill `PARENT` with the chosen development snapshot. Omit `--reuse-mixed` on a first build. This option checks a previous cache and copies only explicitly eligible matching PCM. It does not change the schedule.

```sh
python -m neural_decoder.survey_cache runs/field5/hdsdr runs/field5/historical --withhold benchmarks/field5/withhold.json --out runs/field5/reviewed-bank
python -m neural_decoder.train_field5 --arm inventory --init PARENT --surveys runs/field5/hdsdr runs/field5/historical --bank runs/field5/reviewed-bank --withhold benchmarks/field5/withhold.json --out runs/field5/trials/inventory1 --seed 785381 --frame-budget 4096 --lr 0.000007 --save-every 4500 --quiet-control
```

Reserve each complete comparison for development scoring. The final [verification](verify_selection.py) checks the inputs, training schedules, previous parent hashes, actual visit counts and each stored development prediction against its case list. Recalculate the scores, apply the original rule to the full candidate list, verify the two startup options and compare network tensors with the chosen source before testing. The resulting recording locks are additional to the original development registration and evaluation reference hashes.

## Two more independent reads and a loading check

The additional [primary and intermittent review](https://github.com/parsimo2010/MorseDecode/tree/942ba43/benchmarks/cw/review/dec12/spot2) extends the catalog after inventory1 was designed. Keep the original exposure schedule and exclusion manifest for that run. Use the [cumulative manifest](withhold-extra.json) for runs that add `hdsdr-extra`. Four short training clips with ambiguous marks or spacing remain in the evidence only. The two new readers expressly concurred on one procedural sign pair in different notation. See the [independent recovery study](search.md) on known signal locations.

To reduce contention between random training reads and simultaneous archive surveys, add `--preload-pcm --prefetch` to the inventory1 command above. Load the train-only signed PCM file sequentially, verify it against its SHA-256 and retain the per-clip checks. Prepare one upcoming batch at a time in step order. Preserve the current carrier labels before advancing. Drain the queue at every EMA and optimizer save so exposure counts never include a subsequent batch. This introduces no change to the deployment receiver.

For seed 785381 the inventory has 18,484 updates with schedule digest `a237a2e6148d5dd341644b4d4efa9eefe01818b14f9fcf1460664553c2637c5c`. I compared the first 96 real training batches with and without prefetch, resetting source counters and generator state between passes. The feature and target tensors, frame counts, timing targets, labels, exposures and order were identical. The check included 45 survey updates with 346 new clips, 21 continuous, 16 new timing simulations, six earlier simulations, four real splices, three original batches and one hybrid. The CPU Torch RNG state was unchanged after both preparations.

## Rechecking physical conflicts

In 76 new training clips from the two HDSDR catalogs, 110 adjacent gaps and one pulse pattern differ from older training annotations. [The two-reader recheck](https://github.com/parsimo2010/MorseDecode/tree/1c0bb92/benchmarks/cw/review/dec12/spot3) used context on both sides of the exact disagreement. Both confirmed 57 new spacing decisions and the weak final dot in G. One gap was contradicted and 52 were uncertain. Exclude all 44 affected clips cumulatively via [withhold-audit.json](withhold-audit.json) in subsequent training that includes `hdsdr-extra`. The earlier exclusion files document the earlier batches. Cross-checking every one of the 76 clips with `Previous.overlap` confirms all were already skipped in new training because of overlapping previous supervision. No test evidence entered this audit.

Rebuild the anonymous cuts using `python benchmarks/field5/gap_review.py hdsdr WORK OUT hdsdr hdsdr-extra`, where WORK contains the original blind survey pack directories, OUT is the target path and the two reviewed catalogs are installed under `runs/field5`. Check the resulting key hash against `b475d1f55611cdbaad59fc37aa197254421e28dab16c29f3082c29964939f050`. The dose of ambiguous short clips in the original matched comparisons preceded these additional exclusions. Keep the same locked development inputs for all comparisons.

## Faster bank loading on a mounted filesystem

The initial inventory run loaded signed PCM once through a memory map. For subsequent runs `--preload-pcm` uses a sequential bulk read and optionally tries `CWFORMER_PCM_MIRROR` for a file named after the audio SHA-256 with suffix `.s16`. The canonical bank index, data length and selected clip order remain mandatory. Copy only this training bank into the cache. The entire loaded array must match its frozen checksum before the reader can consume it. Each draw still verifies the reference length, training split and exact PCM. Without the environment variable or if the mirror is absent the bulk read uses the registered bank. This optional training optimization leaves the greedy deployment receiver unchanged.

## Independent checks on the drift pass

The two additional pairs re-examined all 58 [HDSDR](https://github.com/parsimo2010/MorseDecode/tree/cdaba5b/benchmarks/cw/review/dec12/spot4) and 10 [earlier](https://github.com/parsimo2010/MorseDecode/tree/cdaba5b/benchmarks/cw/review/dec12/spot5) drift clips proposed for use. Retain 47 and eight respectively. Exclude all 13 disputed clips, bringing the cumulative [withhold list](withhold-sweeps.json) to 75. Keep earlier runs bound to their original inputs. Both new catalogs and the updated exclusions are required together for training with those sweeps.
