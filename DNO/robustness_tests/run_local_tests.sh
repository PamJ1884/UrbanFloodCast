#!/bin/bash
# Local (CPU) run-level tests of the DNO robustness flags. Results under $OUT (default /tmp/robustness_smoke/dno).
#   bash DNO/robustness_tests/run_local_tests.sh [defaults|resume|smoke ...]
# defaults: the base commit (BASE, default 0e5af9e = R6) and this tree, same arguments (R6's flags, defaults of
#           the new flags), 2 epochs, 3 train / 2 valid: valid_loss_per_channel csv must be identical.
# resume:   --select_metric rmse_a, schedule 4 epochs (--lr_schedule_end stop, cap 6): 4 vs 2 + 2 (--resume), 2 train / 2 valid.
# smoke:    L9 row L5 (lr 1e-3, width 14, weight decay 1e-4), common stopping rule, 3 epochs, 5 train / 2 valid,
#           --open_log; then the opened-files check.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${PY:-$HOME/miniforge3/envs/dno/bin/python}"
DATA="${DATA:-$HOME/flood/02_data/CityCAT_Winchester/pt/stockbridge_phase2plus3_300_v01}"
MANIFEST="$DATA/stockbridge_phase2plus3_300_manifest.csv"
OUT="${OUT:-/tmp/robustness_smoke/dno}"
BASE="${BASE:-0e5af9e}"
export PHD_EVAL="${PHD_EVAL:-$HOME/flood/01_repositories/phd-workflows/eval}"
export CUDA_VISIBLE_DEVICES=""   # CPU: bit-for-bit comparisons, and the 6 GB workstation GPU is too small
mkdir -p "$OUT"
R6=(--model_type DNO --strategy oneshot --T 24 --batch_size 1 --rain_input_scale 3.6e6 --seed 1884 --verbose 1
    --dem_norm global_active --mask_channel --loss_mask active --skip_test_eval --expected_active 32249
    --channel_weights 1,0.25,0.25 --dno_width 10 --local_branch conv3x3 --local_zero_init
    --learning_rate 0.001 --lmbda 0.0001 --ntest 45 --suffix t --txt_suffix t)
STOP=(--select_metric rmse_a --early_stopping 30 --min_delta_rel 0.005)

run_defaults() {
    local d="$OUT/defaults"; rm -rf "$d"; mkdir -p "$d/base_code"
    git -C "$REPO" archive "$BASE" DNO | tar -x -C "$d/base_code"
    local common=("${R6[@]}" --data_path "$DATA" --epochs 2 --early_stopping 200 --lr_schedule_epochs 200
                  --ntrain 3 --nvalid 2)
    (cd "$d/base_code" && "$PY" DNO/DNO_main.py "${common[@]}" --results_path "$d/base") > "$d/base.log" 2>&1 &
    (cd "$REPO" && "$PY" DNO/DNO_main.py "${common[@]}" --results_path "$d/new") > "$d/new.log" 2>&1 &
    wait
    "$PY" "$REPO/DNO/robustness_tests/check_robustness.py" compare --a "$(ls -d "$d"/base/*_t)" \
        --b "$(ls -d "$d"/new/*_t)" --files valid_loss_per_channel_t.csv --state model.pt | tee "$d/compare.json"
}

run_resume() {
    local d="$OUT/resume"; rm -rf "$d"; mkdir -p "$d"
    local common=("${R6[@]}" "${STOP[@]}" --data_path "$DATA" --epochs 6 --lr_schedule_epochs 4 --lr_schedule_end stop --ntrain 2 --nvalid 2
                  --results_path "$d")
    "$PY" "$REPO/DNO/DNO_main.py" "${common[@]}" --run_dir "$d/full4" > "$d/full4.log" 2>&1 &
    ( "$PY" "$REPO/DNO/DNO_main.py" "${common[@]}" --run_dir "$d/split" --interrupt_after_epoch 2 > "$d/split_a.log" 2>&1
      "$PY" "$REPO/DNO/DNO_main.py" "${common[@]}" --run_dir "$d/split" --resume > "$d/split_b.log" 2>&1 ) &
    wait
    "$PY" "$REPO/DNO/robustness_tests/check_robustness.py" compare --a "$d/full4" --b "$d/split" \
        --files valid_scores_t.csv,valid_loss_per_channel_t.csv --state checkpoint_last.pt | tee "$d/compare.json"
    "$PY" "$REPO/DNO/robustness_tests/check_robustness.py" compare --a "$d/full4" --b "$d/split" \
        --files valid_scores_t.csv --state model.pt > "$d/compare_best.json"
}

run_smoke() {
    local d="$OUT/smoke_L5"; rm -rf "$d"
    "$PY" "$REPO/DNO/DNO_main.py" "${R6[@]}" "${STOP[@]}" --data_path "$DATA" \
        --learning_rate 1e-3 --dno_width 14 --lmbda 1e-4 \
        --epochs 3 --lr_schedule_epochs 200 --lr_schedule_end stop --ntrain 5 --nvalid 2 --results_path "$OUT" --run_dir "$d" \
        --open_log "$OUT/smoke_L5_opened.txt" > "$OUT/smoke_L5.log" 2>&1
    "$PY" "$REPO/DNO/robustness_tests/check_robustness.py" open-log --log "$OUT/smoke_L5_opened.txt" \
        --pt-manifest "$MANIFEST" | tee "$OUT/smoke_L5_openlog.json"
}

for t in "${@:-defaults resume smoke}"; do
    for x in $t; do "run_$x"; done
done
