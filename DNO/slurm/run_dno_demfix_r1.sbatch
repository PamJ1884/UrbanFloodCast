#!/usr/bin/env bash

#SBATCH --account=comet_smhfs
#SBATCH --job-name=dno300_demfix_r1
#SBATCH --partition=gpu-s_free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --output=/nobackup/proj/comet_smhfs/c4063745/logs/%x-%j.out
#SBATCH --error=/nobackup/proj/comet_smhfs/c4063745/logs/%x-%j.err
# Resources as the original run (job 2610310 dno300_rain_corr: 4 CPUs, 32G, 1 GPU, limit 05:00:00, elapsed 2:53:28).

# DNO Stockbridge Phase 2+3 (300 events, seed 1884): R1 = DEM/domain fix only, everything else as the original run.
# Copied from ResearchPam_HPC/jobs/dno_stockbridge_phase2plus3_corrected_100epochs.sbatch (same container,
# repository, data, arguments); changes: --dem_norm global_active --mask_channel --loss_mask active
# --skip_test_eval (the test split is never listed or loaded), epochs 100, early stopping 50, LR cosine over 100 epochs (as the original),
# new output folder, and an audit of every .pt file opened (the job fails if a test path appears).
# The log directory must exist: mkdir -p /nobackup/proj/comet_smhfs/c4063745/logs
#   sbatch $HOME/flood/01_repositories/UrbanFloodCast/DNO/slurm/run_dno_demfix_r1.sbatch

set -euo pipefail

module load apptainer/1.4.1

IMAGE="$HOME/ResearchPam_HPC/containers/urbanfloodcast_pytorch_2.1.2_cu121_v2.sif"
REPO="$HOME/flood/01_repositories/UrbanFloodCast"
DATA_ROOT="$HOME/flood/02_data/CityCAT_Winchester/pt/stockbridge_phase2plus3_300_v01"

OUTPUT_ROOT="$HOME/flood/03_outputs/UrbanFloodCast/comet"
OUTPUT="$OUTPUT_ROOT/stockbridge_300_demfix_r1_v01"
SUFFIX=stockbridge_300_demfix_r1

mkdir -p "$OUTPUT_ROOT"

export MPLCONFIGDIR="/tmp/matplotlib-${USER}-${SLURM_JOB_ID}"
mkdir -p "$MPLCONFIGDIR"

if [[ ! -f "$IMAGE" ]]; then
    echo "Container not found: $IMAGE" >&2
    exit 1
fi

if [[ ! -d "$DATA_ROOT/train" ]]; then
    echo "Dataset not found: $DATA_ROOT" >&2
    exit 1
fi

if [[ -e "$OUTPUT" ]]; then
    echo "Output directory already exists: $OUTPUT" >&2
    echo "Refusing to overwrite existing results." >&2
    exit 2
fi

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

mkdir -p "$OUTPUT"
OPEN_LOG="$OUTPUT/opened_pt_files_${SLURM_JOB_ID}.txt"

echo "========================================"
echo "DNO Stockbridge Phase 2+3 training, demfix r1"
echo "Job ID: $SLURM_JOB_ID"
echo "Host: $(hostname)"
echo "Start: $(date --iso-8601=seconds)"
echo "Git: $BRANCH $(git rev-parse HEAD)"
echo "Split used: 210 train / 45 valid (test not loaded)"
echo "Epochs: 100 | early stopping: 50 | LR: cosine over 100 epochs (as the original)"
echo "Seed: 1884"
echo "Output: $OUTPUT"
echo "========================================"

nvidia-smi --query-gpu=name,memory.total,memory.free \
    --format=csv,noheader

START_SECONDS=$SECONDS

apptainer exec --nv "$IMAGE" \
    python DNO/DNO_main.py \
    --data_path "$DATA_ROOT" \
    --results_path "$OUTPUT" \
    --suffix "$SUFFIX" \
    --txt_suffix "$SUFFIX" \
    --model_type DNO \
    --strategy oneshot \
    --T 24 \
    --ntrain 210 \
    --nvalid 45 \
    --ntest 45 \
    --epochs 100 \
    --batch_size 1 \
    --learning_rate 0.001 \
    --lmbda 0.0001 \
    --early_stopping 50 \
    --rain_input_scale 3.6e6 \
    --seed 1884 \
    --verbose 1 \
    --dem_norm global_active \
    --mask_channel \
    --loss_mask active \
    --skip_test_eval \
    --expected_active 32249 \
    --open_log "$OPEN_LOG"

ELAPSED_SECONDS=$((SECONDS - START_SECONDS))

N_TEST=$(grep -c '/test/' "$OPEN_LOG" || true)
echo "PT files opened: $(sort -u "$OPEN_LOG" | wc -l) unique, test paths: $N_TEST"
if [[ "$N_TEST" != 0 ]]; then
    echo "Test files were opened" >&2
    exit 3
fi

echo
echo "========================================"
echo "Training completed successfully"
echo "End: $(date --iso-8601=seconds)"
echo "Total script runtime: ${ELAPSED_SECONDS} seconds"
echo "Output: $OUTPUT"
echo "========================================"
