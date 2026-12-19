"""Checks of the robustness-study changes of DNO_main.py (run locally on the CPU).

    python DNO/robustness_tests/check_robustness.py compat --checkpoint .../model.pt --data-root PT300 \
        --export-dir .../predictions/DNO/<run>/valid --pt-manifest .../manifest.csv --out /tmp/...
    python DNO/robustness_tests/check_robustness.py shapes --data-root PT300
    python DNO/robustness_tests/check_robustness.py open-log --log opened.txt --pt-manifest .../manifest.csv
    python DNO/robustness_tests/check_robustness.py compare --a RUN_A --b RUN_B [--files f1,f2] [--state]

compat: the checkpoint is evaluated on the valid events with DNO_main.py's validation code path
(model(x).view, masked_relative_loss with the checkpoint's channel weights; summed over events / nvalid),
which must reproduce the stored best_valid_loss; the same predictions go through
phd-workflows eval/valid_scoring.py (the per-epoch RMSE_A of --select_metric rmse_a), compared with
score_predictions.py run on the existing export of the same checkpoint (relative tolerance 1e-6).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

DNO_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DNO_DIR))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import robustness_utils as RU  # noqa: E402
from models.DNO import DNO  # noqa: E402
from utils25 import (LpLoss, channel_weights_from_checkpoint, domain_config_from_checkpoint,  # noqa: E402
                     dno_arch_from_checkpoint, flood_data, masked_relative_loss, num_input_channels,
                     parameter_counts)

T_OUT = 24


def load_model(ckpt, device):
    domain = domain_config_from_checkpoint(ckpt)
    arch = dno_arch_from_checkpoint(ckpt)
    n_in = num_input_channels(domain["mask_channel"])
    model = DNO(num_channels=n_in, width=arch["dno_width"], initial_step=1, pad=False, factor=1,
                local_branch=arch["local_branch"]).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return model, domain


def cmd_compat(a):
    device = torch.device("cpu")
    ckpt = torch.load(a.checkpoint, map_location=device)
    model, domain = load_model(ckpt, device)
    rain = float(ckpt.get("rain_input_scale", 1.0))
    data = flood_data(path_root=Path(a.data_root) / "valid", train=False, strategy="oneshot", T_in=1, T_out=T_OUT,
                      rain_input_scale=rain, **domain)
    data.data = sorted(data.data, key=lambda p: Path(p).name)
    ids = RU.valid_event_ids(data)
    VS = RU.import_valid_scoring(a.phd_eval_dir or RU.DEFAULT_PHD_EVAL)
    scorer = VS.ValidScorer(VS.mask_from_pt(data.data[0]))
    lploss = LpLoss(size_average=False)
    cw = channel_weights_from_checkpoint(ckpt)
    loader = torch.utils.data.DataLoader(data, batch_size=1, shuffle=False)
    valid_l2, Sy, Sx = 0.0, 305, 326
    with torch.no_grad():
        for i, (xx, yy, mask) in enumerate(loader):
            yy = yy * mask
            pred = model(xx).view(len(xx), Sy, Sx, T_OUT, 3)  # get_eval_pred, strategy oneshot
            loss, pred, _ = masked_relative_loss(lploss, pred, yy, mask, 3, channel_weights=cw, return_channels=True)
            valid_l2 += loss.item()
            scorer.add(ids[i], pred[0, ..., 0].permute(2, 0, 1).float().numpy(),
                       yy[0, ..., 0].permute(2, 0, 1).float().numpy())
            print(f"  {ids[i]} loss {loss.item():.6f}", flush=True)
    valid_loss = valid_l2 / len(ids)
    s = scorer.summary()

    # score_predictions.py on the existing export
    sys.path.insert(0, str(Path(a.phd_eval_dir or RU.DEFAULT_PHD_EVAL)))
    import score_predictions as SP

    out = Path(a.out) if a.out else Path(tempfile.mkdtemp(prefix="dno_compat_score_"))
    summ = SP.main(["--manifest", str(a.pt_manifest), "--split", "valid", "--pred", f"DNO={a.export_dir}",
                    "--out", str(out), "--overwrite"])
    ref = summ["aggregates"]["DNO"]
    keys = {"rmse_A": ref["macro"]["rmse_A"]["mean"], "csi_0.05": ref["macro"]["csi_0.05"]["mean"],
            "csi_0.3": ref["macro"]["csi_0.3"]["mean"], "pod_0.05": ref["macro"]["pod_0.05"]["mean"],
            "far_0.05": ref["macro"]["far_0.05"]["mean"], "rmse_A_pooled": ref["pooled"]["rmse_A"]}
    rel = {k: abs(s[k] - v) / abs(v) for k, v in keys.items()}
    stored = float(ckpt["best_valid_loss"])
    res = {
        "checkpoint": str(a.checkpoint), "epoch": ckpt["epoch"], "device": "cpu",
        "valid_loss_recomputed": valid_loss, "valid_loss_stored": stored,
        "valid_loss_rel_diff": abs(valid_loss - stored) / stored,
        "per_epoch_path": {k: s[k] for k in keys}, "score_predictions": keys, "relative_diff": rel,
        "rmse_A_within_1e-6": rel["rmse_A"] <= 1e-6, "score_predictions_out": str(out),
    }
    print(json.dumps(res, indent=2))
    return res


def cmd_shapes(a):
    torch.manual_seed(0)
    valid_dir = Path(a.data_root) / "valid"
    train_first = sorted((Path(a.data_root) / "train").glob("*.pt"))[0]
    from utils25 import dem_global_constants
    consts = dem_global_constants(torch.load(train_first, map_location="cpu")[..., 0, 4], expected_active=32249)
    data = flood_data(path_root=valid_dir, train=False, strategy="oneshot", T_in=1, T_out=T_OUT, rain_input_scale=3.6e6,
                      dem_norm="global_active", mask_channel=True, loss_mask="active", dem_constants=consts)
    data.data = sorted(data.data, key=lambda p: Path(p).name)[:1]
    xx, yy, mask = next(iter(torch.utils.data.DataLoader(data, batch_size=1)))
    lploss = LpLoss(size_average=False)
    out = {}
    for width, depth in ((20, 5), (10, 3)):
        # --depth is parsed by DNO_main.py but never passed to DNO: the architecture does not depend on it
        m = DNO(num_channels=6, width=width, initial_step=1, pad=False, factor=1, local_branch="conv3x3",
                local_zero_init=True)
        with torch.no_grad():
            raw = m(xx).view(1, 305, 326, T_OUT, 3)
            _, pred = masked_relative_loss(lploss, raw, yy * mask, mask, 3, channel_weights=(1.0, 0.25, 0.25))
        inactive = ~mask[0, :, :, 0, 0]
        out[f"width{width}_depth{depth}"] = {
            "output_shape": list(pred.shape), "inactive_cells": int(inactive.sum()),
            "max_abs_inactive_after_mask": float(pred[0][inactive].abs().max()),
            "max_abs_inactive_raw": float(raw[0][inactive].abs().max()),
            "parameter_counts": parameter_counts(m)}
    print(json.dumps(out, indent=2))
    return out


def cmd_open_log(a):
    with open(a.pt_manifest, newline="") as f:
        rows = list(csv.DictReader(f))
    test_ids = {r["event_id"] for r in rows if r["split"] == "test"}
    test_short = {i.split("_")[0] for i in test_ids}
    paths = [l.strip() for l in Path(a.log).read_text().splitlines() if l.strip()]
    bad = [p for p in paths if "/test/" in p or Path(p).stem in test_ids or Path(p).stem.split("_")[0] in test_short]
    res = {"log": a.log, "opened": len(paths), "distinct": len(set(paths)), "test_paths": bad,
           "folders": sorted({str(Path(p).parent) for p in paths})}
    print(json.dumps(res, indent=2))
    if bad:
        sys.exit(1)
    return res


def cmd_compare(a):
    """Compare two run folders: the listed CSV/text files exactly (and numerically), and with --state the
    model state of the last checkpoints."""
    A, B = Path(a.a), Path(a.b)
    res = {}
    for name in a.files.split(","):
        ta, tb = (A / name).read_text().splitlines(), (B / name).read_text().splitlines()
        identical = ta == tb
        maxrel = 0.0
        if not identical and len(ta) == len(tb):
            for la, lb in zip(ta[1:], tb[1:]):
                for x, y in zip(la.split(","), lb.split(",")):
                    try:
                        fx, fy = float(x), float(y)
                    except ValueError:
                        continue
                    if fx != fy:
                        maxrel = max(maxrel, abs(fx - fy) / max(abs(fy), 1e-30))
        res[name] = {"identical": identical, "rows": (len(ta), len(tb)), "max_rel_diff": maxrel}
    if a.state:
        sa = torch.load(A / a.state, map_location="cpu")
        sb = torch.load(B / a.state, map_location="cpu")
        ka, kb = sa["state_dict"], sb["state_dict"]
        res[a.state] = {"same_keys": list(ka) == list(kb),
                        "bit_identical": all(torch.equal(ka[k], kb[k]) for k in ka),
                        "max_abs_diff": max(float((ka[k] - kb[k]).abs().max()) for k in ka)}
    print(json.dumps(res, indent=2))
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compat")
    c.add_argument("--checkpoint", required=True)
    c.add_argument("--data-root", required=True)
    c.add_argument("--export-dir", required=True)
    c.add_argument("--pt-manifest", required=True)
    c.add_argument("--phd-eval-dir", default=None)
    c.add_argument("--out", default=None)
    s = sub.add_parser("shapes")
    s.add_argument("--data-root", required=True)
    o = sub.add_parser("open-log")
    o.add_argument("--log", required=True)
    o.add_argument("--pt-manifest", required=True)
    m = sub.add_parser("compare")
    m.add_argument("--a", required=True)
    m.add_argument("--b", required=True)
    m.add_argument("--files", required=True)
    m.add_argument("--state", default=None)
    a = p.parse_args(argv)
    return {"compat": cmd_compat, "shapes": cmd_shapes, "open-log": cmd_open_log, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
