#!/usr/bin/env bash
# Word boundaries at crop edges and a transcript-constrained margin for greedy CTC.
set -euo pipefail
run=${RUN_DIR:-runs/strict-field/train}
init=${INIT_MODEL:-"$run/keycode-empirical/best.pt"}
catalog=${CATALOG:-data/morsedecode-cw/corpus.json}
cache=${CACHE_DIR:-"$HOME/.local/share/cw-field-cache/keytrack"}
export MIOPEN_FIND_MODE=FAST OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
for arm in control edges margin; do
    extra=()
    if [[ $arm != control ]]; then extra+=(--receiver-starts .68); fi
    if [[ $arm == margin ]]; then extra+=(--greedy-margin .45); fi
    dest="$run/argmax-$arm"
    mkdir -p "$dest"
    python -u -m neural_decoder.train_field --out "$dest" --init "$init" --catalog "$catalog" \
        --profile keycode --cache "$cache" --mark-targets "${MARKS:-runs/v3-marks.json}" \
        --dev-challenge "${DEV_STRESS:-runs/v3-challenge-valid/cases.json}" \
        --steps 2100 --eval-every 175 --save-every 350 --seed 795801 --ema .987 \
        --lr .000012 --warmup 65 --branch-lr-scale 3 --capture-balance .42 --pair-rate .20 \
        --replay .23 --weak-replay .9 --field-stress --hybrid .30 --key-loss .14 --sender-timings \
        --tempo-balance --word-gap-loss .10 --spelling-loss .07 --guidance .09 --depthwise-nhwc \
        "${extra[@]}" | tee "$dest/log.txt"
done
