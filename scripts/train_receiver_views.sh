#!/usr/bin/env bash
# Matched source-RF and wider-band trials. Run once per named arm or run the full list.
set -euo pipefail
run=${RUN_DIR:-runs/receiver-views}
baseline=${INIT_MODEL:-runs/v3-publication/cwformer-field-v3-single.pt}
catalog=${CATALOG:-data/morsedecode-cw/corpus.json}
arms=("$@")
if [[ ${#arms[@]} -eq 0 ]]; then arms=(control rf narrow-wide receiver-wide); fi
export MIOPEN_FIND_MODE=FAST OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
for arm in "${arms[@]}"; do
    profile=keycode
    extra=()
    case "$arm" in
        control) ;;
        rf) extra+=(--rf-replay .68) ;;
        narrow-wide) extra+=(--rf-replay .68 --rf-wide-rate .46) ;;
        receiver-wide) profile=receiver; extra+=(--rf-replay .68 --rf-wide-rate .46) ;;
        *) echo "Unknown RF trial $arm" >&2; exit 2 ;;
    esac
    cache=keytrack
    if [[ $profile == receiver ]]; then cache=receiver-band; fi
    dest="$run/trials/$arm"
    mkdir -p "$dest"
    python -u -m neural_decoder.train_field --out "$dest" --init "$baseline" --catalog "$catalog" \
        --profile "$profile" --cache "$HOME/.local/share/cw-field-cache/$cache" \
        --mark-targets "${MARKS:-runs/v3-marks.json}" --dev-challenge "${DEV_STRESS:-runs/v3-challenge-valid/cases.json}" \
        --steps 1800 --eval-every 150 --save-every 300 --seed 413812 --ema .987 --workers 3 --threads 2 \
        --lr .000016 --warmup 75 --branch-lr-scale 5 --capture-balance .46 --pair-rate .20 \
        --replay .20 --weak-replay .88 --hybrid .45 --rf-cache "$run/train" --field-stress --tempo-balance \
        --sender-timings --clean-teacher "$baseline" --consistency .20 --key-loss .12 --spelling-loss .07 \
        --guidance .09 --word-gap-loss .07 --depthwise-nhwc "${extra[@]}" | tee "$dest/log.txt"
done
