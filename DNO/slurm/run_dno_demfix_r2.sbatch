#!/bin/bash
#SBATCH --job-name=dno_demfix_r2
#SBATCH --account=comet_smhfs
#SBATCH --partition=gpu-s_free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=/nobackup/proj/comet_smhfs/c4063745/logs/%x-%j.out
#SBATCH --error=/nobackup/proj/comet_smhfs/c4063745/logs/%x-%j.err
# Resources as the original run (job 2610310 dno300_rain_corr: 4 CPUs, 32G, 1 GPU, 2:53:28 for 100 epochs); time limit doubled for 200 epochs (~5.8 h expected).

# DNO Stockbridge 300 (seed 1884), R2 = R1 + 200 epochs, cosine LR ending at the last batch of epoch 199 (--lr_schedule_epochs 200), early stopping 200 so the full 200 epochs run; checkpoint still = best valid loss.
# Test split never listed or loaded (--skip_test_eval); every .pt file opened is logged to
# $RES/opened_pt_files_<jobid>.txt and the job fails if a test path appears there.
#
# PYTHON (required): the python command of the original DNO run, e.g.
#   PYTHON="apptainer exec --nv $HOME/ResearchPam_HPC/containers/<dno>.sif python"
# Launch from anywhere (the log directory must exist):
#   PYTHON="..." sbatch $HOME/flood/01_repositories/UrbanFloodCast/DNO/slurm/run_dno_demfix_r2.sbatch

set -euo pipefail

: "${PYTHON:?set PYTHON to the python command of the original DNO environment (see the header)}"
REPO_DIR="${REPO_DIR:-$HOME/flood/01_repositories/UrbanFloodCast}"
DATA_PATH="${DATA_PATH:-/mnt/nfs/home/c4063745/flood/02_data/CityCAT_Winchester/pt/stockbridge_phase2plus3_300_v01}"
RES="${RES:-/mnt/nfs/home/c4063745/flood/03_outputs/UrbanFloodCast/comet/stockbridge_300_demfix_r2_v01}"
SUFFIX=stockbridge_300_demfix_r2

cd "$REPO_DIR"
read -ra PY <<< "$PYTHON"
if [[ "${PY[0]}" == apptainer ]]; then
    module load apptainer/1.4.1
fi

branch=$(git rev-parse --abbrev-ref HEAD)
if [[ "$branch" != dno-demfix ]]; then echo "ERROR: branch $branch, expected dno-demfix" >&2; exit 1; fi
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
    echo "ERROR: tracked files modified in $REPO_DIR" >&2; git status --short --untracked-files=no >&2; exit 1
fi
mkdir -p "$RES"
OPEN_LOG="$RES/opened_pt_files_${SLURM_JOB_ID:-local}.txt"

echo "===== DNO demfix r2 ====="
echo "Date: $(date) | Host: $(hostname) | Job: ${SLURM_JOB_ID:-none} | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo ?)"
echo "Git branch: $branch | commit: $(git rev-parse HEAD)"
echo "Python: $PYTHON"
echo "Data: $DATA_PATH"
echo "Results: $RES"

$PYTHON DNO/DNO_main.py \
    --results_path "$RES" --suffix "$SUFFIX" --txt_suffix "$SUFFIX" \
    --verbose 1 --T 24 --ntrain 210 --nvalid 45 --seed 1884 \
    --model_type DNO --depth 4 --modes 12 --width 20 \
    --epochs 200 --early_stopping 200 --batch_size 1 --learning_rate 0.001 --lmbda 0.0001 \
    --strategy oneshot --rain_input_scale 3.6e6 --data_path "$DATA_PATH" \
    --dem_norm global_active --mask_channel --loss_mask active --skip_test_eval --lr_schedule_epochs 200 \
    --expected_active 32249 --open_log "$OPEN_LOG"
# --modes/--width/--depth are not used by the DNO (hard-coded modes 20/14/20 x 8, width 10); passed
# only so the stored args match the original run.

n_test=$(grep -c '/test/' "$OPEN_LOG" || true)
echo "PT files opened: $(sort -u "$OPEN_LOG" | wc -l) unique | test paths: $n_test"
if [[ "$n_test" != 0 ]]; then echo "ERROR: test files were opened" >&2; exit 1; fi
echo "Done: $(date)"
