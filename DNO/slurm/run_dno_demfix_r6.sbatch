#!/usr/bin/env bash

#SBATCH --account=comet_smhfs
#SBATCH --job-name=dno300_demfix_r6
#SBATCH --partition=gpu-s_free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=11:00:00
#SBATCH --output=/nobackup/proj/comet_smhfs/c4063745/logs/%x-%j.out
#SBATCH --error=/nobackup/proj/comet_smhfs/c4063745/logs/%x-%j.err
# Resources as R4 (job 3074323: 4 CPUs, 32G, 1 GPU). Time limit from probe job 3198627 (same node as R4 reference): 1.03x R4 per training sample, peak reserved GPU memory 6.4 GiB (R4 5.5) -> ~7.1 h expected; R4's 200-epoch run took 6.9 h.

# DNO Stockbridge Phase 2+3 (300 events, seed 1884): R6 = R4 with a local branch ("DNO-local", modified architecture, not the published DNO): residual block x + conv2(GELU(conv1(x))), two 3x3 (y, x) convolutions with kernel 1 in time on the full-resolution 2*width features before fc1 (+7,240 parameters), second convolution zero-initialised (--local_zero_init), so R6 starts as exactly R4's function at step 0; width 10.
# Every R4 flag kept: H-weighted loss 1 : 0.25 : 0.25; 200 epochs, early stopping 200 (checkpoint = best weighted valid loss).
# Copied from ResearchPam_HPC/jobs/dno_stockbridge_phase2plus3_corrected_100epochs.sbatch (same container,
# repository, data, arguments); changes: --dem_norm global_active --mask_channel --loss_mask active
# --skip_test_eval (the test split is never listed or loaded), epochs 200, early stopping 200, LR cosine over 200 epochs (lr 0 at the last batch of epoch 199),
# --local_branch conv3x3 --local_zero_init (the only change from R4: the local block; stored in the checkpoint),
# --channel_weights 1,0.25,0.25 (loss = (w_H L_H + w_Vx L_Vx + w_Vy L_Vy) / sum w, in training and in the validation loss that selects the checkpoint),
# new output folder, and an audit of every .pt file opened (the job fails if a test path appears).
# The log directory must exist: mkdir -p /nobackup/proj/comet_smhfs/c4063745/logs
#   sbatch $HOME/flood/01_repositories/UrbanFloodCast/DNO/slurm/run_dno_demfix_r6.sbatch

set -euo pipefail

module load apptainer/1.4.1

IMAGE="$HOME/ResearchPam_HPC/containers/urbanfloodcast_pytorch_2.1.2_cu121_v2.sif"
REPO="$HOME/flood/01_repositories/UrbanFloodCast"
DATA_ROOT="$HOME/flood/02_data/CityCAT_Winchester/pt/stockbridge_phase2plus3_300_v01"

OUTPUT_ROOT="$HOME/flood/03_outputs/UrbanFloodCast/comet"
OUTPUT="$OUTPUT_ROOT/stockbridge_300_demfix_r6_v01"
SUFFIX=stockbridge_300_demfix_r6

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
echo "DNO Stockbridge Phase 2+3 training, demfix r6"
echo "Job ID: $SLURM_JOB_ID"
echo "Host: $(hostname)"
echo "Start: $(date --iso-8601=seconds)"
echo "Git: $BRANCH $(git rev-parse HEAD)"
echo "Split used: 210 train / 45 valid (test not loaded)"
echo "Epochs: 200 | early stopping: 200 | LR: cosine over 200 epochs (lr 0 at the last batch of epoch 199)"
echo "Channel weights (H, Vx, Vy): 1,0.25,0.25"
echo "DNO width: 10 | local branch: conv3x3 (DNO-local), conv2 zero-initialised"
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
    --epochs 200 \
    --batch_size 1 \
    --learning_rate 0.001 \
    --lmbda 0.0001 \
    --early_stopping 200 \
    --rain_input_scale 3.6e6 \
    --seed 1884 \
    --verbose 1 \
    --dem_norm global_active \
    --mask_channel \
    --loss_mask active \
    --skip_test_eval \
    --expected_active 32249 \
    --open_log "$OPEN_LOG" \
    --lr_schedule_epochs 200 \
    --channel_weights 1,0.25,0.25 \
    --local_branch conv3x3 \
    --local_zero_init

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
