#!/usr/bin/env bash
# Matched timing-context and measured-sender synthesis experiments.
set -euo pipefail
run=${RUN_DIR:-runs/strict-field/train}
init=${INIT_MODEL:-runs/v3-publication/cwformer-field-v3-single.pt}
catalog=${CATALOG:-data/morsedecode-cw/corpus.json}
cache=${CACHE_DIR:-"$HOME/.local/share/cw-field-cache/keytrack"}
export MIOPEN_FIND_MODE=FAST OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
for arm in keycode-empirical rhythm-empirical rhythm-control; do
    profile=${arm%-*}
    extra=()
    if [[ $arm == *-empirical ]]; then extra+=(--sender-timings); fi
    dest="$run/$arm"
    mkdir -p "$dest"
    python -u -m neural_decoder.train_field --out "$dest" --init "$init" --catalog "$catalog" \
        --profile "$profile" --cache "$cache" --mark-targets "${MARKS:-runs/v3-marks.json}" \
        --dev-challenge "${DEV_STRESS:-runs/v3-challenge-valid/cases.json}" \
        --steps 3000 --eval-every 250 --save-every 500 --seed 595713 --ema .989 \
        --lr .000021 --warmup 70 --branch-lr-scale 6 --capture-balance .45 --pair-rate .16 \
        --replay .30 --weak-replay .90 --field-stress --hybrid .36 --key-loss .18 \
        --tempo-balance --clean-teacher "$init" --consistency .3 --word-gap-loss .09 \
        --spelling-loss .07 --guidance .10 --depthwise-nhwc "${extra[@]}" | tee "$dest/log.txt"
done
