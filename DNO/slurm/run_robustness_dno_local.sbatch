#!/usr/bin/env bash
#SBATCH --account=comet_smhfs
#SBATCH --job-name=rob_dno_local
#SBATCH --partition=gpu-s_free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user=FILL_ME
#SBATCH --output=/nobackup/proj/comet_smhfs/c4063745/logs/%x-%A_%a.out
#SBATCH --error=/nobackup/proj/comet_smhfs/c4063745/logs/%x-%A_%a.err
# Robustness study (Stockbridge), DNO-local: one row of a design CSV of phd-workflows robustness/design.py per array task.
#   sbatch --array=0-9%1 DNO/slurm/run_robustness_dno_local.sbatch \
#       $HOME/flood/01_repositories/phd-workflows/robustness/designs/runs_dno_local_phaseA.csv
#   DRY_RUN=1 TASK_ID=3 bash DNO/slurm/run_robustness_dno_local.sbatch <csv>   # prints the decision and the command only
# Fixed recipe = R6 (run_dno_demfix_r6.sbatch): DEM fix (global_active), mask channel, masked loss, channel weights
# 1:0.25:0.25, local branch conv3x3 (zero init), hard-coded spectral modes, strategy oneshot, rain scale 3.6e6,
# 210 train / 45 valid, test never listed or loaded (--skip_test_eval; opened .pt files audited).
# Varied per row: --learning_rate, --dno_width, --lmbda (weight decay); seed from the row.
# --depth, --width and --modes are not passed: DNO_main.py parses them but the DNO never uses them.
# Stopping rule (decisions 14-15 Dec 2026): cosine LR over 200 epochs (--lr_schedule_epochs 200), held at its final
# value and the run stops at the end of the schedule (--lr_schedule_end stop, stop reason schedule_end); patience
# never counts before the schedule ends, so every run trains 200 epochs as R6 did; cap 300 (--epochs 300) and
# patience 30 / min-delta-rel 0.005 are passed for the record. Best checkpoint = lowest valid RMSE_A over all epochs.
# Output: $OUT_ROOT/<phase>/<run_id>/ (final.json present -> skipped; checkpoint_last.pt present -> --resume).
# Time: R6 ~124 s/epoch, width 20 ~131 s/epoch (+ RMSE_A scoring) -> ~7-8 h for 200 epochs; limit 24 h.
set -euo pipefail
CSV="${1:?usage: sbatch --array=0-9%1 run_robustness_dno_local.sbatch <runs_dno_local_phaseX.csv>}"
TASK="${SLURM_ARRAY_TASK_ID:-${TASK_ID:?set SLURM_ARRAY_TASK_ID (sbatch --array) or TASK_ID}}"
PHD="${PHD:-$HOME/flood/01_repositories/phd-workflows}"
# shellcheck source=/dev/null
source "$PHD/robustness/sbatch_common.sh"
IMAGE="$HOME/ResearchPam_HPC/containers/urbanfloodcast_pytorch_2.1.2_cu121_v2.sif"
REPO="${REPO:-$HOME/flood/01_repositories/UrbanFloodCast}"
DATA_ROOT="$HOME/flood/02_data/CityCAT_Winchester/pt/stockbridge_phase2plus3_300_v01"
OUT_ROOT="${OUT_ROOT:-$HOME/flood/03_outputs/UrbanFloodCast/comet/robustness_v01}"

rob_read_row "$CSV" "$TASK" "learning_rate dno_width lmbda"
[[ "$ROB_MODEL" == DNO-local ]] || { echo "ERROR: row model $ROB_MODEL, expected DNO-local" >&2; exit 1; }
RUN_DIR="$OUT_ROOT/$ROB_PHASE/$ROB_RUN_ID"
OPEN_LOG="$OUT_ROOT/$ROB_PHASE/opened_files/${ROB_RUN_ID}_${SLURM_JOB_ID:-dryrun}.txt"
rob_decide "$RUN_DIR"
RESUME=(); [[ "$ROB_MODE" == resume ]] && RESUME=(--resume)
CMD=(apptainer exec --nv "$IMAGE" python DNO/DNO_main.py
     --data_path "$DATA_ROOT" --results_path "$OUT_ROOT/$ROB_PHASE" --run_dir "$RUN_DIR"
     --suffix "$ROB_RUN_ID" --txt_suffix "$ROB_RUN_ID"
     --model_type DNO --strategy oneshot --T 24 --ntrain 210 --nvalid 45 --ntest 45 --batch_size 1
     --rain_input_scale 3.6e6 --seed "$ROB_SEED" --verbose 1
     --dem_norm global_active --mask_channel --loss_mask active --skip_test_eval --expected_active 32249
     --channel_weights 1,0.25,0.25 --local_branch conv3x3 --local_zero_init
     --epochs 300 --lr_schedule_epochs 200 --lr_schedule_end stop
     --select_metric rmse_a --early_stopping 30 --min_delta_rel 0.005 --phd_eval_dir "$PHD/eval"
     --open_log "$OPEN_LOG"
     "${ROB_VARIED[@]}" "${ROB_EXTRA[@]}" "${RESUME[@]}")

echo "===== Robustness DNO-local | task $TASK | $ROB_RUN_ID ($ROB_CONFIG_ID, seed $ROB_SEED) | $(date --iso-8601=seconds) ====="
echo "CSV: $CSV"
rob_print_mode "$RUN_DIR"
[[ "$ROB_MODE" == done ]] && exit 0
echo "Command: ${CMD[*]}"
if [[ "${DRY_RUN:-0}" == 1 ]]; then echo "DRY_RUN=1: not run"; exit 0; fi

module load apptainer/1.4.1
[[ -f "$IMAGE" ]] || { echo "Container not found: $IMAGE" >&2; exit 1; }
[[ -d "$DATA_ROOT/valid" ]] || { echo "Dataset not found: $DATA_ROOT" >&2; exit 1; }
[[ -f "$PHD/eval/valid_scoring.py" ]] || { echo "phd-workflows eval/valid_scoring.py missing (branch robustness-study)" >&2; exit 1; }
cd "$REPO"
BRANCH=$(git rev-parse --abbrev-ref HEAD)
[[ "$BRANCH" == robustness-infra ]] || { echo "Branch is $BRANCH, expected robustness-infra" >&2; exit 1; }
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
    echo "Tracked files modified in $REPO:" >&2; git status --short --untracked-files=no >&2; exit 1
fi
echo "Host: $(hostname) | job ${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-none}}_${SLURM_ARRAY_TASK_ID:-}"
echo "Git: $BRANCH $(git rev-parse HEAD) | phd-workflows: $(git -C "$PHD" rev-parse --abbrev-ref HEAD) $(git -C "$PHD" rev-parse HEAD)"
nvidia-smi
export MPLCONFIGDIR="/tmp/matplotlib-${USER}-${SLURM_JOB_ID:-local}"; mkdir -p "$MPLCONFIGDIR"
[[ "$ROB_MODE" == incomplete ]] && rob_move_incomplete "$RUN_DIR"
mkdir -p "$(dirname "$OPEN_LOG")"
START=$SECONDS
"${CMD[@]}"
N_TEST=$(grep -c '/test/' "$OPEN_LOG" || true)
echo "PT files opened: $(sort -u "$OPEN_LOG" | wc -l) unique, test paths: $N_TEST | $((SECONDS - START)) s"
[[ "$N_TEST" == 0 ]] || { echo "Test files were opened" >&2; exit 3; }
[[ -f "$RUN_DIR/final.json" ]] && echo "final.json written" || echo "No final.json (interrupted?): resubmit to resume"
