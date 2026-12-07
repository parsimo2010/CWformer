#!/usr/bin/env bash
set -euo pipefail
export MIOPEN_FIND_MODE=FAST OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HSA_ENABLE_DXG_DETECTION=1
parent=$(python -c 'import json; print(json.load(open("runs/greedy-risk/selection.json"))["neural"]["path"])')
for arm in expanded spliced future; do
    folder="runs/local-carriers/trials/$arm"
    mkdir -p "$folder"
    if [[ -f "$folder/ema-6000.pt" && -f "$folder/last.pt" ]]; then continue; fi
    resume=()
    if [[ -f "$folder/last.pt" ]]; then resume+=(--resume "$folder/last.pt"); fi
    python -u -m neural_decoder.train_continuous --arm "$arm" --out "$folder" --seed 417902 \
        --lr 0.000010 --steps 6000 --init "$parent" --cache "$HOME/.local/share/cw-field-cache/receiver-band" \
        "${resume[@]}" | tee -a "$folder/log.txt"
done
