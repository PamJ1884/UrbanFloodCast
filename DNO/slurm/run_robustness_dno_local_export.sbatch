#!/usr/bin/env bash
#SBATCH --account=comet_smhfs
#SBATCH --job-name=rob_dno_export
#SBATCH --partition=gpu-s_free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user=FILL_ME
#SBATCH --output=/nobackup/proj/comet_smhfs/c4063745/logs/%x-%j.out
#SBATCH --error=/nobackup/proj/comet_smhfs/c4063745/logs/%x-%j.err
# Robustness study, phase C for DNO-local: export the best checkpoint (model.pt = lowest valid RMSE_A) of every
# finished run of a design CSV on the 45 VALID events, then collect.py (table + selection rule).
#   sbatch DNO/slurm/run_robustness_dno_local_export.sbatch [runs_dno_local_phaseA.csv]
#   DRY_RUN=1 bash DNO/slurm/run_robustness_dno_local_export.sbatch    # prints what would be done
# Per run: <OUT_ROOT>/<phase>/<run_id>/model.pt (final.json required) ->
#   <PRED>/DNO/robustness_v01/<phase>/<run_id>/valid/<event_id>.npy + meta.json + export_report.json
#   (export_predictions_dno.py, on the GPU like the training validation; meta.json: checkpoint path and sha256,
#   epoch, export commit, the checkpoint's full args, its select metric and logged RMSE_A, final.json summary).
# An export whose meta.json already has the checkpoint's sha256 and checks_ok is skipped; any other non-empty export
# folder stops the job (nothing is overwritten). Only the valid folder is given to the exporter; every opened file
# of the exporter and of collect.py is logged by phd-workflows robustness/open_log_run.py (exit 3 on a test path).
# Then: collect.py dno_local <phase> -> ~/flood/03_outputs/comparisons/eval_protocol/robustness_v01/dno_local_<phase>.{csv,md}
# and _selection.json (score_predictions.py on each export; cached under .../robustness_v01/scores/).
# The phase B CSV is NOT generated here.
set -euo pipefail
PHD="${PHD:-$HOME/flood/01_repositories/phd-workflows}"
CSV="${1:-$PHD/robustness/designs/runs_dno_local_phaseA.csv}"
IMAGE="$HOME/ResearchPam_HPC/containers/urbanfloodcast_pytorch_2.1.2_cu121_v2.sif"
REPO="${REPO:-$HOME/flood/01_repositories/UrbanFloodCast}"
PT_MANIFEST="$HOME/flood/02_data/CityCAT_Winchester/pt/stockbridge_phase2plus3_300_v01/stockbridge_phase2plus3_300_manifest.csv"
RUNS_ROOT="${RUNS_ROOT:-$HOME/flood/03_outputs}"
OUT_ROOT="$RUNS_ROOT/UrbanFloodCast/comet/robustness_v01"
COLLECT_OUT="${COLLECT_OUT:-$HOME/flood/03_outputs/comparisons/eval_protocol/robustness_v01}"
PRED="${PRED:-$HOME/flood/03_outputs/comparisons/eval_protocol/predictions}"
read -ra RUN_PY <<< "${PY:-apptainer exec --nv $IMAGE python}"   # PY: local tests only
DEVICE="${DEVICE:-cuda}"
DRY="${DRY_RUN:-0}"

[[ -f "$CSV" ]] || { echo "ERROR: $CSV not found" >&2; exit 1; }
PHASE=$(awk -F, 'NR == 2 {print $4}' "$CSV")
mapfile -t RUN_IDS < <(awk -F, 'NR > 1 {print $2}' "$CSV")
LOGDIR="$OUT_ROOT/$PHASE/opened_files"
echo "===== DNO-local phase C export | $(date --iso-8601=seconds) | job ${SLURM_JOB_ID:-none} ====="
echo "CSV: $CSV | phase $PHASE | ${#RUN_IDS[@]} runs | runs $OUT_ROOT/$PHASE | predictions $PRED/DNO/robustness_v01/$PHASE"

if [[ "$DRY" != 1 ]]; then
    if [[ "${RUN_PY[0]}" == apptainer ]]; then
        module load apptainer/1.4.1
        [[ -f "$IMAGE" ]] || { echo "Container not found: $IMAGE" >&2; exit 1; }
    fi
    for f in "$PT_MANIFEST" "$PHD/robustness/collect.py" "$PHD/robustness/open_log_run.py" "$PHD/eval/score_predictions.py"; do
        [[ -f "$f" ]] || { echo "ERROR: $f not found" >&2; exit 1; }
    done
    cd "$REPO"
    BRANCH=$(git rev-parse --abbrev-ref HEAD)
    [[ "$BRANCH" == robustness-infra ]] || { echo "Branch is $BRANCH, expected robustness-infra" >&2; exit 1; }
    if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
        echo "Tracked files modified in $REPO" >&2; git status --short --untracked-files=no >&2; exit 1
    fi
    echo "Git: $BRANCH $(git rev-parse HEAD) | phd-workflows: $(git -C "$PHD" rev-parse --abbrev-ref HEAD) $(git -C "$PHD" rev-parse HEAD)"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
    mkdir -p "$LOGDIR"
fi

missing=()
for rid in "${RUN_IDS[@]}"; do
    run="$OUT_ROOT/$PHASE/$rid"
    exp="$PRED/DNO/robustness_v01/$PHASE/$rid/valid"
    if [[ ! -f "$run/final.json" || ! -f "$run/model.pt" ]]; then
        echo "$rid: not finished (no final.json / model.pt) -> not exported"; missing+=("$rid"); continue
    fi
    sha=$(sha256sum "$run/model.pt" | cut -d' ' -f1)
    if [[ -f "$exp/meta.json" ]] && grep -q "\"checkpoint_sha256\": \"$sha\"" "$exp/meta.json" \
            && grep -q '"checks_ok": true' "$exp/meta.json"; then
        echo "$rid: export of this checkpoint already present ($sha) -> skipped"; continue
    fi
    if [[ -d "$exp" && -n "$(ls -A "$exp" 2>/dev/null)" ]]; then
        echo "ERROR: $exp is not empty and does not hold a valid export of $run/model.pt; not overwriting" >&2; exit 1
    fi
    cmd=("${RUN_PY[@]}" "$PHD/robustness/open_log_run.py" --log "$LOGDIR/export_${rid}_${SLURM_JOB_ID:-dryrun}.txt"
         --pt-manifest "$PT_MANIFEST" -- DNO/export_predictions_dno.py --checkpoint "$run/model.pt"
         --pt-manifest "$PT_MANIFEST" --predictions-root "$PRED" --model-name DNO
         --run-id "robustness_v01/$PHASE/$rid" --device "$DEVICE")
    echo "$rid: export -> $exp"
    echo "  ${cmd[*]}"
    [[ "$DRY" == 1 ]] || "${cmd[@]}"
done

collect=("${RUN_PY[@]}" "$PHD/robustness/open_log_run.py" --log "$LOGDIR/collect_${SLURM_JOB_ID:-dryrun}.txt"
         --pt-manifest "$PT_MANIFEST" -- "$PHD/robustness/collect.py" dno_local "$PHASE" --design-dir "$(dirname "$CSV")"
         --runs-root "$RUNS_ROOT" --predictions-root "$PRED" --out-root "$COLLECT_OUT" --manifest "$PT_MANIFEST")
echo "===== collect.py ====="
echo "  ${collect[*]}"
[[ ${#missing[@]} == 0 ]] || echo "WARNING: ${#missing[@]} runs not finished (${missing[*]}): the selection is provisional"
if [[ "$DRY" == 1 ]]; then echo "DRY_RUN=1: nothing run"; exit 0; fi
"${collect[@]}"
echo "===== Done: $(date --iso-8601=seconds) ====="
