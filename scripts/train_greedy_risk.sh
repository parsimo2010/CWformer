#!/usr/bin/env bash
set -euo pipefail
export MIOPEN_FIND_MODE=FAST OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HSA_ENABLE_DXG_DETECTION=1
test -f benchmarks/greedy-risk/keying-tempo-audit.json
for arm in mixed spacing risk; do
    out="runs/greedy-risk/trials/$arm"
    mkdir -p "$out"
    if [[ -f "$out/ema-4500.pt" && -f "$out/last.pt" ]]; then continue; fi
    state=()
    if [[ -f "$out/last.pt" ]]; then state+=(--resume "$out/last.pt"); fi
    python -u -m neural_decoder.train_continuous --arm "$arm" --out "$out" --seed 741926 --lr 0.000012 \
        --init runs/continuous-field/trials/crop/ema-1500.pt \
        --cache "$HOME/.local/share/cw-field-cache/receiver-band" "${state[@]}" | tee -a "$out/log.txt"
done
