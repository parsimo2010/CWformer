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
