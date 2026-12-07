#!/usr/bin/env bash
set -euo pipefail
export MIOPEN_FIND_MODE=FAST OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
root=${RUN_DIR:-runs/receiver-views}
arms=("$@")
if ((${#arms[@]} == 0)); then arms=(contest-control contest-reception); fi
for arm in "${arms[@]}"; do
    sources=(runs/new-20m/train/reviewed-training.json)
    case "$arm" in
        contest-control) ;;
        contest-reception) sources+=("$root/contests/training.json") ;;
        *) echo "Unrecognized contest training arm: $arm" >&2; exit 2 ;;
    esac
    dest="$root/trials/$arm"
    mkdir -p "$dest"
    python -u -m neural_decoder.train_field --out "$dest" --init "$root/trials/receiver-wide/best.pt" \
        --profile receiver --catalog "${CATALOG:-data/morsedecode-cw/corpus.json}" \
        --cache "$HOME/.local/share/cw-field-cache/receiver-band" --mark-targets "${MARKS:-runs/v3-marks.json}" \
        --dev-challenge "${DEV_STRESS:-runs/v3-challenge-valid/cases.json}" --steps 3600 --eval-every 150 \
        --save-every 300 --seed 724137 --ema .989 --workers 3 --threads 2 --lr .000012 --warmup 75 \
        --branch-lr-scale 4 --capture-balance .48 --pair-rate .20 --replay .22 --weak-replay .90 --hybrid .52 \
        --rf-cache "$root/train" --rf-replay .53 --rf-wide-rate .46 --field-stress --tempo-balance --sender-timings \
        --clean-teacher "${FIELD_TEACHER:-runs/v3-publication/cwformer-field-v3-single.pt}" --consistency .16 \
        --masked-receiver .12 --key-loss .12 --spelling-loss .07 --guidance .09 --word-gap-loss .07 \
        --depthwise-nhwc --session-labels "${sources[@]}" --session-replay .56 | tee "$dest/log.txt"
done
