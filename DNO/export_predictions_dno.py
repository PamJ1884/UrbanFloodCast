"""Export DNO water-depth predictions to the common evaluation format (Stockbridge).

Run from the repository root:
    python DNO/export_predictions_dno.py \
        --checkpoint .../model.pt \
        --pt-manifest ~/flood/02_data/CityCAT_Winchester/pt/stockbridge_phase2plus3_300_v01/stockbridge_phase2plus3_300_manifest.csv \
        --predictions-root ~/flood/03_outputs/comparisons/eval_protocol/predictions \
        --run-id seed1884_rainscale_100epochs [--device auto|cpu|cuda]

Inference is DNO's own code, not a reimplementation: the model is built and
loaded exactly as in evaluate_stockbridge_dno.py (DNO(num_channels=5 or 6,
width=dno_width, initial_step=1, pad=False, factor=1, local_branch) with
dno_width and local_branch from the checkpoint, default 10 and 'none';
strict state_dict), the
inputs come from utils25.flood_data (oneshot, T_in=1, T_out=24, rain scale
from the checkpoint) and the forward pass is evaluate_stockbridge_dno.
evaluate_events (as in DNO_main.py: prediction * validity mask).

Events: only the <manifest folder>/valid PT folder is given to flood_data;
its files must be exactly the valid event_ids of the manifest (asserted), so
no test event is loaded.

Output: <root>/DNO/<run-id>/valid/<event_id>.npy, float32 (24, 305, 326) =
H (channel 0 of the DNO output) at T1..T24 in metres. DNO's target is
pde[..., 1:25, :3], so the time alignment is native. Two differences with
DNO's own outputs, both recorded in meta.json:
  * inactive cells are set to 0 by this exporter: DNO's validity mask is
    ~isnan(target) and the PT stores H = 0 (not NaN) on inactive cells, so
    DNO predicts there;
  * no clamp: negative depths are kept (eval/metrics.py clamps at 0).
Vx and Vy are not exported.

Checks (export_report.json; exit 1 if one fails):
  (a) the active cells of every exported file equal DNO's evaluator
      prediction bit for bit;
  (b) DNO's evaluator metrics (depth_rmse_m, depth_mae_m, csi_0.01m/0.10m/
      0.50m, max_predicted_depth_m: full 305x326 raster, CSI with '>'),
      recomputed with its own functions from the prediction with DNO's
      inactive values, equal the evaluator's records (CSI and maximum
      exactly; RMSE and MAE within --tolerance, 1e-6, because the evaluator
      reduces in float32 on its device); the same metrics from
      the exported file (inactive = 0) are reported with their differences
      (not a failure: that is the zeroing of the inactive cells);
  (c) every file is float32 (24, 305, 326), finite, 0 on inactive cells.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from DNO.evaluate_stockbridge_dno import (  # noqa: E402
    T_IN, T_OUT, evaluate_events, resolve_rain_input_scale, select_device)
from DNO.models.DNO import DNO  # noqa: E402
from DNO.utils25 import (CHANNEL_NAMES, channel_weights_from_checkpoint, critical_success_index,  # noqa: E402
                         domain_config_from_checkpoint, dno_arch_from_checkpoint, dno_variant_name,
                         flood_data, num_input_channels, parameter_counts)

SHAPE = (T_OUT, 305, 326)
REPRODUCED = ["depth_rmse_m", "depth_mae_m", "csi_0.01m", "csi_0.10m", "csi_0.50m", "max_predicted_depth_m"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--pt-manifest", type=Path, required=True)
    p.add_argument("--predictions-root", type=Path, required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--model-name", default="DNO")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--tolerance", type=float, default=1e-6,
                   help="relative tolerance of check (b): the evaluator reduces in float32 on its device, the "
                        "recomputation on the CPU (CSI and maxima must match exactly anyway)")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args(argv)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit():
    try:
        head = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--untracked-files=no", "--", "DNO"],
                                        text=True).strip()
        return head + ("-dirty" if dirty else "")
    except Exception:
        return None


def evaluator_metrics(pred_depth: np.ndarray, target_depth: np.ndarray, valid: np.ndarray | None = None) -> dict:
    """DNO evaluator depth metrics (evaluate_events) on (Y, X, 24) arrays, its own functions: RMSE, MAE and
    maximum over the validity-mask cells (all cells for checkpoints without loss_mask=active), CSI on the
    full raster."""
    pred = torch.from_numpy(pred_depth)
    target = torch.from_numpy(target_depth)
    v = torch.ones_like(pred, dtype=torch.bool) if valid is None else torch.from_numpy(valid)
    diff = pred[v] - target[v]
    out = {"depth_rmse_m": float(torch.sqrt(torch.mean(diff.square()))),
           "depth_mae_m": float(torch.mean(torch.abs(diff))),
           "max_predicted_depth_m": float(torch.max(pred[v]))}
    for thr, name in ((0.01, "csi_0.01m"), (0.10, "csi_0.10m"), (0.50, "csi_0.50m")):
        out[name] = float(critical_success_index(pred.reshape(1, -1, 1), target.reshape(1, -1, 1), thr))
    return out


def training_final_summary(checkpoint_path):
    """Key fields of final.json next to the checkpoint (DNO_main.py --run_dir), or None."""
    f = Path(checkpoint_path).parent / "final.json"
    if not f.is_file():
        return None
    d = json.loads(f.read_text())
    keys = ("best_epoch", "best_epoch_index0", "best_valid_rmse_a", "stop_reason", "epochs_run", "gpu_hours",
            "lr_schedule_epochs", "lr_schedule_end", "git_commit", "git_commits", "select_metric")
    return {"path": str(f), "sha256": sha256_file(f), **{k: d.get(k) for k in keys}}


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-12)


def main(argv=None):
    t0 = time.perf_counter()
    args = parse_args(argv)
    manifest_path = args.pt_manifest.expanduser()
    with manifest_path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    valid_ids = sorted(r["event_id"] for r in rows if r["split"] == "valid")
    test_ids = {r["event_id"] for r in rows if r["split"] == "test"}
    valid_dir = manifest_path.parent / "valid"
    files = sorted(p.stem for p in valid_dir.glob("*.pt"))
    if files != valid_ids:
        sys.exit(f"{valid_dir} does not hold exactly the {len(valid_ids)} valid events of the manifest "
                 f"(extra {sorted(set(files) - set(valid_ids))[:5]}, missing {sorted(set(valid_ids) - set(files))[:5]})")
    assert not test_ids & set(files), "test events in the valid folder"

    out = args.predictions_root.expanduser() / args.model_name / args.run_id / "valid"
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        sys.exit(f"{out} is not empty; use --overwrite")
    out.mkdir(parents=True, exist_ok=True)
    device = select_device(args.device)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    rain_input_scale = resolve_rain_input_scale(checkpoint, None)
    domain = domain_config_from_checkpoint(checkpoint)  # original defaults for checkpoints without the keys
    dataset = flood_data(path_root=str(valid_dir), T_in=T_IN, T_out=T_OUT, train=False, strategy="oneshot",
                         rain_input_scale=rain_input_scale, **domain)
    loaded = [Path(p).stem for p in dataset.data]
    assert loaded == sorted(loaded, key=lambda n: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", n)])
    assert set(loaded) == set(valid_ids) and not test_ids & set(loaded), "flood_data selected non-valid events"
    n_in = num_input_channels(domain["mask_channel"])
    if checkpoint.get("num_input_channels") is not None:
        assert int(checkpoint["num_input_channels"]) == n_in, (checkpoint["num_input_channels"], n_in)
    arch = dno_arch_from_checkpoint(checkpoint)  # width 10, no local branch for checkpoints without the keys
    model = DNO(num_channels=n_in, width=arch["dno_width"], initial_step=1, pad=False, factor=1,
                local_branch=arch["local_branch"]).to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    variant = dno_variant_name(arch["local_branch"])
    counts = parameter_counts(model)
    model_str = (f"DNO(num_channels={n_in}, width={arch['dno_width']}, initial_step=1, pad=False, factor=1"
                 + ("" if arch["local_branch"] == "none" else f", local_branch='{arch['local_branch']}'") + ")")
    print(f"{variant}: {model_str} | {counts['tensor_elements']:,} tensor elements, "
          f"{counts['real_parameters']:,} real parameters (complex counted twice)", flush=True)
    print(f"DNO epoch {checkpoint['epoch']} | rain_input_scale {rain_input_scale:g} | "
          f"dem_norm {domain['dem_norm']} | mask_channel {domain['mask_channel']} | loss_mask {domain['loss_mask']} | "
          f"device {device} | "
          f"{len(loaded)} valid events", flush=True)

    channel_weights = channel_weights_from_checkpoint(checkpoint)  # (1, 1, 1) for checkpoints without the key
    records, arrays = evaluate_events(model, dataset, device, (SHAPE[1], SHAPE[2]), channel_weights)
    rec_by_id = {r["event_id"]: r for r in records}

    report = {"events": {}, "loaded_events": loaded}
    a_bad, b_bad, c_bad = [], [], []
    worst_b, worst_npy = {k: 0.0 for k in REPRODUCED}, {k: 0.0 for k in REPRODUCED}
    for eid in loaded:
        arr = arrays[eid]
        pred = arr["predicted_depth"].astype(np.float32)  # (Y, X, 24), DNO prediction * validity mask
        target = arr["target_depth"].astype(np.float32)
        active = arr["active_mask"]
        export = np.transpose(pred, (2, 0, 1)).copy()
        inactive_values = export[:, ~active]
        export[:, ~active] = 0.0
        np.save(out / f"{eid}.npy", export.astype(np.float32))
        back = np.load(out / f"{eid}.npy")
        # (a) active cells == evaluator prediction
        if not np.array_equal(back[:, active], np.transpose(pred, (2, 0, 1))[:, active]):
            a_bad.append(eid)
        # (c) format
        if back.dtype != np.float32 or back.shape != SHAPE or not np.isfinite(back).all() or \
                (back[:, ~active] != 0).any():
            c_bad.append(eid)
        # (b) evaluator metrics from the raw prediction (must equal its records) and from the file
        valid_cells = arr["validity_mask"]
        raw_m = evaluator_metrics(pred, target, valid_cells)
        npy_m = evaluator_metrics(np.transpose(back, (1, 2, 0)).copy(), target, valid_cells)
        diffs_raw = {k: rel(raw_m[k], rec_by_id[eid][k]) for k in REPRODUCED}
        diffs_npy = {k: rel(npy_m[k], rec_by_id[eid][k]) for k in REPRODUCED}
        if any(d > (args.tolerance if k in ("depth_rmse_m", "depth_mae_m") else 0.0)
               for k, d in diffs_raw.items()):
            b_bad.append(eid)
        for k in REPRODUCED:
            worst_b[k] = max(worst_b[k], diffs_raw[k])
            worst_npy[k] = max(worst_npy[k], diffs_npy[k])
        report["events"][eid] = {
            "relative_lp_loss": rec_by_id[eid]["relative_lp_loss"],
            "relative_lp_loss_by_channel": dict(zip(CHANNEL_NAMES, map(float, arr["relative_lp_loss_by_channel"]))),
            "evaluator": {k: rec_by_id[eid][k] for k in REPRODUCED},
            "from_raw_prediction": raw_m, "from_exported_file": npy_m,
            "inactive_cells_predicted": {"max_abs_m": float(np.abs(inactive_values).max()),
                                         "fraction_nonzero": float((inactive_values != 0).mean())},
            "negative_active_fraction": float((back[:, active] < 0).mean()),
            "min_active_m": float(back[:, active].min()),
        }
        print(f"  {eid}: rmse {rec_by_id[eid]['depth_rmse_m']:.5f} | file rmse {npy_m['depth_rmse_m']:.5f} | "
              f"inactive max |pred| {np.abs(inactive_values).max():.4f} m", flush=True)

    report["checks"] = {
        "a_active_cells_equal_evaluator_prediction": {"ok": not a_bad, "failed": a_bad},
        "b_evaluator_metrics_reproduced_from_raw_prediction": {"ok": not b_bad, "failed": b_bad,
                                                               "max_relative_diff": worst_b,
                                                               "tolerance_rmse_mae": args.tolerance,
                                                               "tolerance_csi_max": 0.0},
        "b_evaluator_metrics_from_exported_file_inactive_zero": {
            "ok": None, "note": "differences come only from setting the inactive cells to 0",
            "max_relative_diff": worst_npy},
        "c_format": {"ok": not c_bad, "failed": c_bad},
    }
    mean_lp = float(np.mean([rec_by_id[e]["relative_lp_loss"] for e in loaded]))
    ckpt_best = checkpoint.get("best_valid_loss")
    run_nvalid = (checkpoint.get("args") or {}).get("nvalid") if isinstance(checkpoint, dict) else None
    n_cmp = min(int(run_nvalid), len(loaded)) if run_nvalid and int(run_nvalid) > 0 else len(loaded)
    mean_lp_run = float(np.mean([rec_by_id[e]["relative_lp_loss"] for e in loaded[:n_cmp]]))
    report["valid_loss"] = {
        "mean_relative_lp_loss_exporter_all": mean_lp,
        "mean_relative_lp_loss_exporter_run_nvalid": mean_lp_run, "run_nvalid_events": loaded[:n_cmp],
        "checkpoint_best_valid_loss": ckpt_best,
        "channel_weights": list(channel_weights),
        "mean_relative_lp_loss_by_channel_run_nvalid": {
            c: float(np.mean([arrays[e]["relative_lp_loss_by_channel"][k] for e in loaded[:n_cmp]]))
            for k, c in enumerate(CHANNEL_NAMES)},
        "checkpoint_best_valid_loss_by_channel": checkpoint.get("best_valid_loss_by_channel"),
        "abs_diff": None if ckpt_best is None else abs(mean_lp_run - float(ckpt_best)),
        "note": "DNO_main's valid loss is the mean over its first nvalid naturally sorted valid events; same "
                "masked definition (prediction and target * validity mask, relative Lp per H, Vx, Vy, combined "
                "as sum_c w_c L_c / sum_c w_c with the checkpoint's channel_weights; default 1,1,1 = mean)"}
    print(f"Valid relative Lp: mean over all {len(loaded)} events {mean_lp:.6f} | over the run's {n_cmp} valid "
          f"events {mean_lp_run:.6f} | checkpoint best_valid_loss {ckpt_best} | channel weights "
          f"{list(channel_weights)} | by channel {report['valid_loss']['mean_relative_lp_loss_by_channel_run_nvalid']}",
          flush=True)
    ok = all(v["ok"] in (True, None) for v in report["checks"].values())
    meta = {
        "model": args.model_name, "run_id": args.run_id, "split": "valid", "event_ids": loaded,
        "test_events_loaded": 0,
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256_file(args.checkpoint),
        "checkpoint_epoch": checkpoint["epoch"], "git_commit": git_commit(),
        "format": "float32 .npy, (24, 305, 326) = (T1..T24, y, x), H in m; inactive cells 0",
        "preprocessing": {
            "inputs": "utils25.flood_data oneshot, T_in=1, T_out=24: [H, Vx, Vy] at T0 repeated over the 24 "
                      "output steps; rainfall log(1 + rain_input_scale * p / 0.01) / 10 at T1..T24; DEM per "
                      "dem_norm (row_l2: NaN -> max + 30, torch.nn.functional.normalize; global_active: "
                      "nearest-active fill, min-max on active cells with dem_constants); active mask channel "
                      "if mask_channel",
            "rain_input_scale": rain_input_scale,
            "dem_norm": domain["dem_norm"], "mask_channel": domain["mask_channel"],
            "loss_mask": domain["loss_mask"], "dem_constants": domain["dem_constants"],
            "channel_weights": list(channel_weights),
            "model": model_str,
            "model_variant": variant, "dno_width": arch["dno_width"], "local_branch": arch["local_branch"],
            "local_zero_init": arch["local_zero_init"],
            "parameter_counts": {
                "tensor_elements": counts["tensor_elements"],
                "real_parameters_complex_counted_twice": counts["real_parameters"]},
            "output": "channel 0 (H) of the DNO output at T1..T24 (target pde[..., 1:25, :3]); "
                      "prediction * validity mask as in DNO_main.py (mask = ~isnan(target), all True here; "
                      "with loss_mask=active also * active mask, so inactive cells are exactly 0)",
            "exporter": "inactive cells set to 0 (DNO predicts nonzero values there); no clamp, negatives kept; "
                        "Vx, Vy not exported",
        },
        # training flags and selection of the checkpoint (robustness study; absent keys = older checkpoints)
        "checkpoint_args": checkpoint.get("args") if isinstance(checkpoint, dict) else None,
        "checkpoint_select_metric": checkpoint.get("select_metric", "valid_loss"),
        "checkpoint_valid_rmse_a_logged": checkpoint.get("valid_rmse_a"),
        "checkpoint_valid_scores_logged": checkpoint.get("valid_scores"),
        "training_final_json": training_final_summary(args.checkpoint),
        "pt_manifest": str(manifest_path), "valid_folder": str(valid_dir),
        "device": str(device), "torch": torch.__version__, "host": platform.node(),
        "checks_ok": ok, "seconds": time.perf_counter() - t0,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    (out / "export_report.json").write_text(json.dumps(report, indent=2, default=str))
    for name, c in report["checks"].items():
        print(f"Check {name}: {c['ok']}" + (f" | max rel diff {c['max_relative_diff']}" if "max_relative_diff" in c else ""))
    print(f"{'OK' if ok else 'FAILED'}: {len(loaded)} events -> {out} ({meta['seconds']:.0f} s)", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
