#!/usr/bin/env bash
# Start from the exact released single-network weights. Each arm starts independently.
set -euo pipefail
run=${RUN_DIR:-runs/strict-field/train}
init=${INIT_MODEL:-runs/v3-publication/cwformer-field-v3-single.pt}
catalog=${CATALOG:-data/morsedecode-cw/corpus.json}
cache=${CACHE_DIR:-"$HOME/.local/share/cw-field-cache/keytrack"}
marks=${MARKS:-runs/v3-marks.json}
dev=${DEV_STRESS:-runs/v3-challenge-valid/cases.json}
export MIOPEN_FIND_MODE=FAST OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
for seed in 284113 837349; do
    for weight in 0.14 0; do
        dest="$run/seed-$seed-gap-$weight"
        mkdir -p "$dest"
        python -u -m neural_decoder.train_field --out "$dest" --init "$init" --catalog "$catalog" \
            --profile keycode --cache "$cache" --mark-targets "$marks" --dev-challenge "$dev" \
            --steps 1800 --eval-every 150 --save-every 450 --seed "$seed" --ema .982 \
            --lr .000014 --warmup 40 --branch-lr-scale 3 --capture-balance .45 --pair-rate .12 \
            --replay .19 --weak-replay .78 --field-stress --hybrid .24 --key-loss .12 \
            --spelling-loss .06 --guidance .06 --word-gap-loss "$weight" --depthwise-nhwc | tee "$dest/log.txt"
    done
done
