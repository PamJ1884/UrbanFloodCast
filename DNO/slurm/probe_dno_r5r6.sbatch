#!/usr/bin/env bash

#SBATCH --account=comet_smhfs
#SBATCH --job-name=dno300_r5r6_probe
#SBATCH --partition=gpu-s_free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/nobackup/proj/comet_smhfs/c4063745/logs/%x-%j.out
#SBATCH --error=/nobackup/proj/comet_smhfs/c4063745/logs/%x-%j.err

# Timing / memory probe for R5 (--dno_width 14) and R6 (--local_branch conv3x3, "DNO-local"), then R4 (width 10,
# no local branch) as the reference whose full run is known (R2/R4: ~100 s/epoch, ~6.8 h for 200 epochs).
# Each configuration: every R4 flag, ntrain 10, nvalid 2, 2 epochs, run through DNO_main.py unchanged by
# DNO/diagnostics/probe_train_cost.py, which prints seconds per training sample and peak GPU memory
# (lines starting with PROBE_RESULT). Results go to /nobackup (not under 03_outputs); test never loaded.
#   mkdir -p /nobackup/proj/comet_smhfs/c4063745/logs
#   sbatch $HOME/flood/01_repositories/UrbanFloodCast/DNO/slurm/probe_dno_r5r6.sbatch

set -euo pipefail

module load apptainer/1.4.1

IMAGE="$HOME/ResearchPam_HPC/containers/urbanfloodcast_pytorch_2.1.2_cu121_v2.sif"
REPO="$HOME/flood/01_repositories/UrbanFloodCast"
DATA_ROOT="$HOME/flood/02_data/CityCAT_Winchester/pt/stockbridge_phase2plus3_300_v01"
PROBE_ROOT="/nobackup/proj/comet_smhfs/c4063745/dno_r5r6_probe/${SLURM_JOB_ID}"

export MPLCONFIGDIR="/tmp/matplotlib-${USER}-${SLURM_JOB_ID}"
mkdir -p "$MPLCONFIGDIR"

[[ -f "$IMAGE" ]] || { echo "Container not found: $IMAGE" >&2; exit 1; }
[[ -d "$DATA_ROOT/train" ]] || { echo "Dataset not found: $DATA_ROOT" >&2; exit 1; }

cd "$REPO"
BRANCH=$(git rev-parse --abbrev-ref HEAD)
if [[ "$BRANCH" != dno-demfix ]]; then
    echo "Branch is $BRANCH, expected dno-demfix" >&2
    exit 1
fi
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
    echo "Tracked files modified in $REPO:" >&2
    git status --short --untracked-files=no >&2
    exit 1
fi

mkdir -p "$PROBE_ROOT"
echo "========================================"
echo "DNO R5/R6 probe | Job $SLURM_JOB_ID | $(hostname) | $(date --iso-8601=seconds)"
echo "Git: $BRANCH $(git rev-parse HEAD)"
echo "Output: $PROBE_ROOT"
echo "========================================"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader

N_TEST_TOTAL=0
for CFG in "R5 --dno_width 14" "R6 --local_branch conv3x3" "R4"; do
    set -- $CFG
    LABEL=$1
    shift
    OUT="$PROBE_ROOT/$LABEL"
    mkdir -p "$OUT"
    OPEN_LOG="$OUT/opened_pt_files.txt"
    echo
    echo "---- $LABEL: extra flags: ${*:-none} ----"
    apptainer exec --nv "$IMAGE" \
        python DNO/diagnostics/probe_train_cost.py --label "$LABEL" \
        --data_path "$DATA_ROOT" \
        --results_path "$OUT" \
        --suffix "probe_$LABEL" \
        --txt_suffix "probe_$LABEL" \
        --model_type DNO \
        --strategy oneshot \
        --T 24 \
        --ntrain 10 \
        --nvalid 2 \
        --ntest 45 \
        --epochs 2 \
        --batch_size 1 \
        --learning_rate 0.001 \
        --lmbda 0.0001 \
        --early_stopping 2 \
        --rain_input_scale 3.6e6 \
        --seed 1884 \
        --verbose 0 \
        --dem_norm global_active \
        --mask_channel \
        --loss_mask active \
        --skip_test_eval \
        --expected_active 32249 \
        --open_log "$OPEN_LOG" \
        --lr_schedule_epochs 2 \
        --channel_weights 1,0.25,0.25 \
        "$@"
    N_TEST=$(grep -c '/test/' "$OPEN_LOG" || true)
    echo "$LABEL: PT files opened: $(sort -u "$OPEN_LOG" | wc -l) unique, test paths: $N_TEST"
    N_TEST_TOTAL=$((N_TEST_TOTAL + N_TEST))
done

echo
echo "Summary (PROBE_RESULT lines):"
grep -h "PROBE_RESULT" "/nobackup/proj/comet_smhfs/c4063745/logs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}.out" | cut -c1-400 || true
if [[ "$N_TEST_TOTAL" != 0 ]]; then
    echo "Test files were opened" >&2
    exit 3
fi
echo "Probe completed: $(date --iso-8601=seconds)"
