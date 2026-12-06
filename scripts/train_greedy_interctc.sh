#!/usr/bin/env bash
# Intermediate acoustic character prediction inside the same one-pass causal encoder.
set -euo pipefail
run=${RUN_DIR:-runs/strict-field/train}
init=${INIT_MODEL:-runs/v3-publication/cwformer-field-v3-single.pt}
catalog=${CATALOG:-data/morsedecode-cw/corpus.json}
cache=${CACHE_DIR:-"$HOME/.local/share/cw-field-cache/keytrack"}
export MIOPEN_FIND_MODE=FAST OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
for profile in keycode interctc; do
    dest="$run/conditioning-$profile"
    mkdir -p "$dest"
    python -u -m neural_decoder.train_field --out "$dest" --init "$init" --catalog "$catalog" \
        --profile "$profile" --cache "$cache" --mark-targets "${MARKS:-runs/v3-marks.json}" \
        --dev-challenge "${DEV_STRESS:-runs/v3-challenge-valid/cases.json}" \
        --steps 3500 --eval-every 250 --save-every 500 --seed 820173 --ema .990 \
        --lr .000014 --warmup 100 --branch-lr-scale 8 --capture-balance .5 --pair-rate .20 \
        --replay .20 --weak-replay .88 --field-stress --hybrid .24 --key-loss .13 \
        --word-gap-loss .07 --intermediate-loss .22 --spelling-loss .07 --guidance .09 \
        --depthwise-nhwc | tee "$dest/log.txt"
done
