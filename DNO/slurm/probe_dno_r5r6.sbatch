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

# Probe for R5/R6 (nothing written under 03_outputs; test events never loaded). Disposable pilot output goes to
# $HOME/flood/03_experiments/dno_r5r6_probe/<jobid>/ (/nobackup is not bound in the containers); Slurm logs
# stay in /nobackup (written by Slurm, outside the containers).
# 1. Parameter counts of the reference models, each built and run with its own code
#    (DNO/diagnostics/count_reference_params.py): U-RNN (Stockbridge-URNN + U-RNN code) and RainMSGNN
#    (mSWE-GNN_Stockbridge, PyG container). One forward/backward on one valid event with the model's own
#    training loss: total parameters, parameters with a (non-zero) gradient, unused modules
#    (lines starting with REF_PARAMS).
# 2. Training cost of R5 (--dno_width 20), R6 (--local_branch conv3x3 --local_zero_init, "DNO-local"), then R4
#    (width 10, no local branch) as the reference whose full run is known (~100 s/epoch, ~6.8 h for 200 epochs).
#    Each: every R4 flag, ntrain 10, nvalid 2, 2 epochs, DNO_main.py unchanged run by
#    DNO/diagnostics/probe_train_cost.py: seconds per training sample and peak GPU memory (PROBE_RESULT lines).
# A failing step (e.g. out of memory) is reported and the next step still runs; the job exits non-zero at the end.
#   mkdir -p /nobackup/proj/comet_smhfs/c4063745/logs
#   sbatch $HOME/flood/01_repositories/UrbanFloodCast/DNO/slurm/probe_dno_r5r6.sbatch

set -euo pipefail

module load apptainer/1.4.1

UFC_IMAGE="$HOME/ResearchPam_HPC/containers/urbanfloodcast_pytorch_2.1.2_cu121_v2.sif"
PYG_IMAGE="$HOME/ResearchPam_HPC/containers/stockbridge_swegnn_pyg_torch212_cu121_v01.sif"
REPOS="$HOME/flood/01_repositories"
REPO="$REPOS/UrbanFloodCast"
DATA_ROOT="$HOME/flood/02_data/CityCAT_Winchester/pt/stockbridge_phase2plus3_300_v01"
PROBE_ROOT="$HOME/flood/03_experiments/dno_r5r6_probe/${SLURM_JOB_ID}"
LOG="/nobackup/proj/comet_smhfs/c4063745/logs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}.out"

export MPLCONFIGDIR="/tmp/matplotlib-${USER}-${SLURM_JOB_ID}"
mkdir -p "$MPLCONFIGDIR"

for f in "$UFC_IMAGE" "$PYG_IMAGE"; do
    [[ -f "$f" ]] || { echo "Container not found: $f" >&2; exit 1; }
done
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
for r in Stockbridge-URNN U-RNN mSWE-GNN_Stockbridge; do
    echo "  $r: $(git -C "$REPOS/$r" rev-parse --abbrev-ref HEAD 2>/dev/null || echo '?') $(git -C "$REPOS/$r" rev-parse HEAD 2>/dev/null || echo 'not a git repository')"
done
echo "Output: $PROBE_ROOT"
echo "========================================"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader

FAILED=()

# ---- 1. reference parameter counts
echo
echo "---- U-RNN parameter count ----"
# Retry in the PyG container only if the UFC container failed for another reason than the output path (exit 5).
RC=0
apptainer exec --nv "$UFC_IMAGE" python DNO/diagnostics/count_reference_params.py --model urnn \
    --out "$PROBE_ROOT/params_urnn.json" || RC=$?
if [[ $RC == 5 ]]; then
    echo "U-RNN: output path not writable ($PROBE_ROOT); not retrying"
    FAILED+=("params_urnn")
elif [[ $RC != 0 ]]; then
    echo "U-RNN in $UFC_IMAGE failed (exit $RC); retrying in $PYG_IMAGE"
    apptainer exec --nv "$PYG_IMAGE" python DNO/diagnostics/count_reference_params.py --model urnn \
        --out "$PROBE_ROOT/params_urnn.json" || FAILED+=("params_urnn")
fi
echo
echo "---- RainMSGNN parameter count ----"
apptainer exec --nv "$PYG_IMAGE" python DNO/diagnostics/count_reference_params.py --model rainmsgnn \
    --out "$PROBE_ROOT/params_rainmsgnn.json" || FAILED+=("params_rainmsgnn")

# ---- 2. DNO training cost
N_TEST_TOTAL=0
for CFG in "R5 --dno_width 20" "R6 --local_branch conv3x3 --local_zero_init" "R4"; do
    set -- $CFG
    LABEL=$1
    shift
    OUT="$PROBE_ROOT/$LABEL"
    mkdir -p "$OUT"
    OPEN_LOG="$OUT/opened_pt_files.txt"
    echo
    echo "---- $LABEL: extra flags: ${*:-none} ----"
    apptainer exec --nv "$UFC_IMAGE" \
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
        "$@" || FAILED+=("$LABEL")
    N_TEST=$(grep -c '/test/' "$OPEN_LOG" 2>/dev/null || true)
    echo "$LABEL: PT files opened: $(sort -u "$OPEN_LOG" 2>/dev/null | wc -l) unique, test paths: ${N_TEST:-0}"
    N_TEST_TOTAL=$((N_TEST_TOTAL + ${N_TEST:-0}))
done

echo
echo "========================================"
echo "Summary"
grep -h "^\[urnn\]\|^\[rainmsgnn\]\|^  \[weights\]\|^  \[norm_affine\]" "$LOG" || true
grep -h "^\[R[456]\]" "$LOG" || true
echo "Failed steps: ${FAILED[*]:-none}"
echo "Test paths opened by the DNO runs: $N_TEST_TOTAL"
echo "End: $(date --iso-8601=seconds)"
if [[ "$N_TEST_TOTAL" != 0 ]]; then
    echo "Test files were opened" >&2
    exit 3
fi
[[ ${#FAILED[@]} -eq 0 ]] || exit 4
