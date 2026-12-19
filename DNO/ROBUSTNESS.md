# DNO-local in the Stockbridge robustness study (branch `robustness-infra`)

Base: `dno-demfix` at the R6 commit `0e5af9e`. Every change is a new flag of `DNO/DNO_main.py`, stored in
`model.pt` (`args`, plus `select_metric`, `valid_rmse_a`, `valid_scores`), `checkpoint_last.pt` and
`final.json`. Without the new flags the script trains exactly as before: on the CPU, three pairs of 2-epoch runs
(base `0e5af9e` vs this branch, R6's flags, 3 train / 2 valid, deterministic settings, two processes at a time)
gave identical `valid_loss_per_channel` files and bit-identical `model.pt`. Old checkpoints load and export
unchanged.

## Architecture flags that do nothing

`--depth`, `--width` and `--modes` are parsed by `DNO_main.py` but **never reach the DNO**: `DNO(...)` takes no
depth, its width is `--dno_width`, and the architecture is fixed (fc -> fc0 -> conv0 -> conv7 -> conv8 ->
[local branch] -> fc1 -> fc2: three operator blocks, spectral modes hard-coded to 20/20/8, 14/14/8, 20/20/8 in
y, x, t). `--width` and `--modes` are used by FNO2d / FNO3d only. **R6's logged `depth=4` (and `width=20`,
`modes=12`) never reached the model.** The phase A design therefore varies learning rate, width
(`--dno_width`) and weight decay only (L9 columns c1-c3; decision of 15 Dec 2026).

Parameter counts (mask channel, local branch conv3x3), identical for any `--depth`:

| `--dno_width` | tensor elements | real parameters (complex counted twice) |
| --- | --- | --- |
| 10 (R6, L1, L4, L7) | 4,477,733 | 8,944,933 |
| 14 (L2, L5, L8) | 8,775,873 | 17,531,585 |
| 20 (L3, L6, L9) | 17,909,283 | 35,778,083 |

## New flags

| Flag | Default (= original) | Meaning |
| --- | --- | --- |
| `--select_metric {valid_loss, rmse_a}` | `valid_loss` | `rmse_a`: every epoch the mean valid RMSE_A of H (phd-workflows `eval/valid_scoring.py`: `eval/metrics.py` `evaluate_event`, active mask `threshold_sensitivity.active_mask` of the first valid PT file, macro mean as `score_predictions.py`) on the validation predictions DNO_main already computes (prediction x validity mask, i.e. 0 on inactive cells, as `export_predictions_dno.py` writes them). Best checkpoint = lowest RMSE_A seen; also logs CSI 0.05 / 0.30, POD / FAR 0.05 to `valid_scores_<suffix>.csv` |
| `--min_delta_rel` | 0 | patience (`--early_stopping`) resets only when RMSE_A < ref x (1 - min_delta_rel), ref = value at the last reset; stop when the counter reaches the patience (common rule, identical to U-RNN) |
| `--lr_schedule_end {continue, hold, stop}` | `continue` | end of the cosine schedule (`--lr_schedule_epochs`). `continue`: PyTorch's `CosineAnnealingLR` is periodic, the lr rises again after T_max (original behaviour, never reached by R1-R6). `hold`: lr held at its final value (0); patience counts only after the schedule has ended. `stop`: lr held, patience never counts, the run stops after the last epoch of the schedule (stop reason `schedule_end`) |
| `--run_dir` | timestamped folder | exact output folder; with it `checkpoint_last.pt` is written every epoch and `final.json` at the end |
| `--resume` | off | with `--run_dir`: continue from `checkpoint_last.pt` (model, optimizer, scheduler, RNG states, early-stopping state, per-epoch logs truncated to the checkpoint); refused if any other argument differs |
| `--phd_eval_dir` | `$PHD_EVAL` or `~/flood/01_repositories/phd-workflows/eval` | location of `valid_scoring.py` / `metrics.py` (branch `robustness-study`) |
| `--interrupt_after_epoch` | 0 | tests only: leave after that epoch as a time-out would |

`--learning_rate`, `--lmbda` (Adam weight decay), `--dno_width` already existed; they are in `args` of every
checkpoint and in the exporter's `meta.json`.

## Stopping rule of the robustness runs (decisions of 14-15 Dec 2026)

Common rule: best checkpoint and early stopping on the mean valid RMSE_A, patience 30, `min_delta_rel` 0.005,
cap 300. **Finite LR schedules: patience counts only once the schedule has ended.** DNO-local keeps R6's cosine
over 200 epochs and `--lr_schedule_end stop`: patience never counts before epoch 200 and the run stops at the end
of the schedule (`stop_reason: schedule_end`), so every run trains exactly 200 epochs as R6 did; the best
checkpoint is the lowest valid RMSE_A over all 200 epochs. Row 0 (R6) therefore repeats R6's training
(same seed, schedule and data order; GPU non-determinism aside). `final.json` stores the stop reason
(`patience`, `cap` or `schedule_end`).

## Running

`DNO/slurm/run_robustness_dno_local.sbatch <design CSV>` (one row per array task, `--array=0-9%1`); see
phd-workflows `robustness/README.md`. Output `~/flood/03_outputs/UrbanFloodCast/comet/robustness_v01/<phase>/<run_id>/`;
a run with `final.json` is skipped, one with `checkpoint_last.pt` resumed; `DRY_RUN=1 TASK_ID=<i>` prints the
decision and the command.

## Tests (`DNO/robustness_tests/`, CPU)

* `run_local_tests.sh defaults | resume | smoke` (base vs new; 4 epochs vs 2 + 2 with `--resume`; L5 smoke
  with the opened-files check) and `deterministic_run.py`.
* `check_robustness.py compat` (R6 checkpoint: stored valid loss; per-epoch RMSE_A vs `score_predictions.py`),
  `shapes` (output shape and zeros on inactive cells for (width, depth) = (20, 5), (10, 3)), `open-log`, `compare`.
