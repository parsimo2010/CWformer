#!/usr/bin/env bash
# Run from the CWformer root with a ROCm-enabled Python and the registered inputs.
set -euo pipefail
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} OPENBLAS_NUM_THREADS=1
export MIOPEN_FIND_MODE=FAST
initial=$(python -c 'import json; print(json.load(open("runs/local-carriers/selection.json"))["neural"]["path"])')
arms=("$@")
if [ ${#arms[@]} -eq 0 ]; then
    arms=(base measured real combined)
fi
for arm in "${arms[@]}"; do
    out=runs/field5/trials/"$arm"
    options=()
    case "$arm" in
        real|combined)
            options+=(--surveys runs/field5/hdsdr)
            if [ -n "${FIELD5_HDSDR_BANK:-}" ]; then
                options+=(--bank "$FIELD5_HDSDR_BANK")
            fi ;;
        base|measured) ;;
        *) echo "Unregistered matched continuation $arm" >&2; exit 1 ;;
    esac
    mkdir -p "$out"
    if [ -s "$out/last.pt" ]; then
        options+=(--resume "$out/last.pt")
    fi
    python -u -m neural_decoder.train_field5 --init "$initial" --out "$out" \
        --arm "$arm" --seed 586132 --steps 4500 --lr 0.000009 "${options[@]}" \
        2>&1 | tee -a "$out/log.txt"
    test -s "$out/ema-4500.pt"
done
