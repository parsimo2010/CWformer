#!/usr/bin/env bash
# Matched original-corpus and local-capture continuation from each parent architecture.
set -euo pipefail
run=${RUN_DIR:-runs/receiver-views}
teacher=${FIELD_TEACHER:-runs/v3-publication/cwformer-field-v3-single.pt}
export MIOPEN_FIND_MODE=FAST OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
arms=("$@")
if [[ ${#arms[@]} -eq 0 ]]; then arms=(wide-with-local wide-control previous-with-local previous-control); fi
for arm in "${arms[@]}"; do
    extra=()
    steps=2700; seed=973127; lr=.000012
    case "$arm" in
        wide-*|twenty-*) parent="$run/trials/receiver-wide/best.pt"; cache=receiver-band; extra+=(--rf-wide-rate .46) ;;
        previous-*) parent=$(python -c 'import json;print(json.load(open("runs/strict-field/selection.json"))["neural"]["path"])'); cache=keytrack ;;
        *) echo "Unknown parent $arm" >&2; exit 2 ;;
    esac
    case "$arm" in
        twenty-*) steps=2400; seed=668731; lr=.000014
                  extra+=(--session-labels runs/new-20m/train/reviewed-training.json --session-replay .56) ;;
        *-with-local) extra+=(--session-labels runs/new-20m/train/reviewed-training.json runs/new-40m/train/reviewed-training.json --session-replay .56) ;;
        *-control) ;;
        *) echo "Unknown intervention $arm" >&2; exit 2 ;;
    esac
    profile=$(python -c 'import torch,sys;print(torch.load(sys.argv[1],mmap=True,map_location="cpu",weights_only=True)["profile"])' "$parent")
    if [[ $arm == twenty-phase ]]; then profile=phase; cache=phase-evidence; fi
    if [[ $profile == interctc ]]; then extra+=(--intermediate-loss .22); fi
    dest="$run/trials/$arm"
    mkdir -p "$dest"
    python -u -m neural_decoder.train_field --out "$dest" --init "$parent" --profile "$profile" \
        --catalog "${CATALOG:-data/morsedecode-cw/corpus.json}" --cache "$HOME/.local/share/cw-field-cache/$cache" \
        --mark-targets "${MARKS:-runs/v3-marks.json}" --dev-challenge "${DEV_STRESS:-runs/v3-challenge-valid/cases.json}" \
        --steps "$steps" --eval-every 150 --save-every 300 --seed "$seed" --ema .989 --workers 3 --threads 2 \
        --lr "$lr" --warmup 75 --branch-lr-scale 4 --capture-balance .48 --pair-rate .20 \
        --replay .22 --weak-replay .90 --hybrid .52 --rf-cache "$run/train" --rf-replay .53 \
        --field-stress --tempo-balance --sender-timings --clean-teacher "$teacher" --consistency .16 --masked-receiver .12 \
        --key-loss .12 --spelling-loss .07 --guidance .09 --word-gap-loss .07 --depthwise-nhwc \
        "${extra[@]}" | tee "$dest/log.txt"
done

