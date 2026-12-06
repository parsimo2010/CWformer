#!/usr/bin/env bash
# Run from the repository root with the training Python environment active.
set -euo pipefail
catalog=${CATALOG:-data/morsedecode-cw/corpus.json}
run=${RUN_DIR:-runs/field-v3}
cache=${CACHE_DIR:-"$HOME/.cache/cwformer-v3"}
initial=${INIT_MODEL:-field-balanced-init.pt}
companion=${MORSEDECODE:-"$HOME/MorseDecode"}
export MIOPEN_FIND_MODE=${MIOPEN_FIND_MODE:-FAST}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-3}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
mkdir -p "$run"
python -m neural_decoder.mark_targets --catalog "$catalog" --morsedecode "$companion" --out "$run/marks.json"
python -m neural_decoder.field_challenge --catalog "$catalog" --split valid --out "$run/dev"
python -m neural_decoder.text_prior --catalog "$catalog" --out "$run/prior.pt"

train() {
    local stage=$1 profile=$2 grid=$3 parent=$4
    shift 4
    mkdir -p "$run/$stage"
    python -u -m neural_decoder.train_field --catalog "$catalog" --out "$run/$stage" \
        --profile "$profile" --cache "$cache/$grid" --init "$parent" --depthwise-nhwc "$@" | tee "$run/$stage/log.txt"
}
train dual dual dual "$initial" --steps 240 --eval-every 60 --save-every 240 --lr .000025 \
    --warmup 20 --replay .18 --capture-balance .33 --pair-rate .18 --seed 15381
train weak dual dual "$run/dual/best.pt" --steps 1800 --eval-every 150 --save-every 300 --lr .000025 \
    --warmup 50 --synthetic-warmup 200 --replay .20 --weak-replay .85 --hybrid .15 \
    --branch-lr-scale 12 --capture-balance .33 --pair-rate .12 --seed 41274
train keytrack keytrack keytrack "$run/weak/last.pt" --steps 3600 --eval-every 300 --save-every 300 \
    --lr .000035 --warmup 55 --synthetic-warmup 280 --replay .36 --key-loss .23 --field-stress \
    --weak-replay .85 --element-loss .05 --branch-lr-scale 15 --hybrid .36 --capture-balance .35 --seed 297123
train keycode keycode keytrack "$run/keytrack/last.pt" --steps 4500 --eval-every 300 --save-every 450 \
    --lr .000035 --warmup 45 --synthetic-warmup 250 --replay .32 --weak-replay .85 --hybrid .35 \
    --mark-targets "$run/marks.json" --ema .993 --clean-teacher "$run/weak/last.pt" \
    --dev-challenge "$run/dev/cases.json" --spelling-loss .16 --key-loss .23 --field-stress \
    --element-loss .05 --branch-lr-scale 8 --capture-balance .36 --pair-rate .12 --seed 729185

for stage in risk context pcen; do
    profile=keycode
    grid=keytrack
    if [[ $stage == context ]]; then profile=context; grid=context; fi
    if [[ $stage == pcen ]]; then profile=pcen; fi
    train "$stage" "$profile" "$grid" "$run/keycode/best.pt" --steps 1500 --eval-every 250 --save-every 500 \
        --lr .000022 --warmup 35 --replay .24 --weak-replay .85 --hybrid .36 --mark-targets "$run/marks.json" \
        --ema .985 --clean-teacher "$run/keycode/best.pt" --dev-challenge "$run/dev/cases.json" \
        --risk-weight .8 --spelling-loss .10 --key-loss .18 --field-stress --element-loss .04 \
        --branch-lr-scale 6 --capture-balance .36 --pair-rate .14 --seed 673149
done

train tempo keycode keytrack "$run/keycode/best.pt" --steps 1800 --eval-every 300 --save-every 600 \
    --lr .000018 --warmup 40 --replay .24 --weak-replay .86 --hybrid .56 --tempo-balance \
    --mark-targets "$run/marks.json" --ema .994 --clean-teacher "$run/keycode/best.pt" \
    --dev-challenge "$run/dev/cases.json" --spelling-loss .10 --key-loss .20 --field-stress \
    --element-loss .04 --branch-lr-scale 7 --capture-balance .40 --pair-rate .12 --seed 962913

models=("$run/keytrack/last.pt")
for name in keycode risk context pcen tempo; do
    python -m neural_decoder.average_field "$run/$name-low.pt" "$run/$name/best.pt" --spelling-offset -2
    models+=("$run/$name/best.pt" "$run/$name-low.pt")
done
for name in risk context pcen tempo; do
    python -m neural_decoder.average_field "$run/$name-trained.pt" "$run/$name/last.pt" --ema --spelling-offset -2
    models+=("$run/$name-trained.pt")
done
for weight in .25 .45; do
    paired="$run/acoustic-pilot-$weight.pt"
    python -m neural_decoder.acoustic_ensemble "$run/keycode-low.pt" "$run/keytrack/best.pt" "$paired" --second-weight "$weight"
    models+=("$paired")
done
python -m neural_decoder.acoustic_ensemble "$run/keycode-low.pt" "$run/keytrack/last.pt" "$run/acoustic-track.pt" --second-weight .30
models+=("$run/acoustic-track.pt")
python -m neural_decoder.select_field --catalog "$catalog" --neural-only --text-prior "$run/prior.pt" \
    --select "${models[@]}" \
    --challenge "$run/dev/cases.json" --out "$run/selection.json"
python -m neural_decoder.package_field "$run/selection.json" "$run/cwformer-field-v3.pt"
