"""Phase A tests of --channel_weights (R3/R4 brief). Valid events only; outputs in /tmp only.

    ~/miniforge3/envs/dno/bin/python DNO/diagnostics/test_channel_weights.py

1. Backward compatibility
   a. Checkpoints without the key (original, R2) give channel weights (1, 1, 1).
   b. masked_relative_loss with channel_weights None or (1, 1, 1) is bit-identical to the previous
      implementation (lploss on the masked tensors), on a real valid event with the R2 model.
   c. The exporter (new code) on the R2 checkpoint reproduces R2's stored best valid loss
      0.2925563825501336 (|diff| < 1e-8) and writes files bit-identical to
      predictions/DNO/seed1884_demfix_r2_200epochs/valid/ (export to /tmp/dno_r3r4_test/predictions).
      Also reports R2's masked valid loss for H, Vx, Vy separately.
2. Weighted loss: with (1, 0.25, 0.25) the loss equals sum_c w_c L_c / sum_c w_c in float64, with
   L_c = ||m*(p - y)_c|| / ||m*y_c|| written out explicitly, on a real valid event and on a batch of 2
   (sum over the batch, as LpLoss(size_average=False)); with (1, 1, 1) it equals the current loss exactly.
Exit code 1 if any check fails.
"""

from __future__ import annotations

import csv
import filecmp
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "DNO"))
from models.DNO import DNO  # noqa: E402
from utils25 import (DEFAULT_CHANNEL_WEIGHTS, LpLoss, channel_weights_from_checkpoint,  # noqa: E402
                     domain_config_from_checkpoint, flood_data, masked_relative_loss, num_input_channels)

HOME = Path.home()
DATA = HOME / "flood/02_data/CityCAT_Winchester/pt/stockbridge_phase2plus3_300_v01"
MANIFEST = DATA / "stockbridge_phase2plus3_300_manifest.csv"
R2 = HOME / ("flood/03_outputs/UrbanFloodCast/comet/stockbridge_300_demfix_r2_v01/"
             "2026-12-02_19:30:21.624745_stockbridge_300_demfix_r2/model.pt")
R2_BEST = 0.2925563825501336
R2_EXPORT = HOME / "flood/03_outputs/comparisons/eval_protocol/predictions/DNO/seed1884_demfix_r2_200epochs/valid"
ORIGINAL = HOME / "flood/03_outputs/UrbanFloodCast/local_dno300_corrected/model.pt"
TMP = Path("/tmp/dno_r3r4_test")
W4 = (1.0, 0.25, 0.25)


def old_masked_relative_loss(lploss, pred, target, mask, n_out):
    """masked_relative_loss as of commit 42f797b (verbatim)."""
    pred = pred * mask
    loss = lploss(pred.reshape(len(pred), -1, n_out), (target * mask).reshape(len(target), -1, n_out))
    return loss, pred


def explicit(pred, target, mask, w):
    """sum over the batch of sum_c w_c ||m (p - y)_c|| / ||m y_c|| / sum_c w_c, written out in float64."""
    tot = 0.0
    for b in range(pred.shape[0]):
        L = []
        for c in range(3):
            e = (pred[b, ..., c] * mask[b, ..., c] - target[b, ..., c] * mask[b, ..., c]).reshape(-1)
            y = (target[b, ..., c] * mask[b, ..., c]).reshape(-1)
            L.append(float(torch.sqrt((e.double() ** 2).sum()) / torch.sqrt((y.double() ** 2).sum())))
        tot += sum(wc * lc for wc, lc in zip(w, L)) / sum(w)
    return tot


def main():
    rows = list(csv.DictReader(MANIFEST.open()))
    test_ids = {r["event_id"] for r in rows if r["split"] == "test"}
    valid_ids = sorted(r["event_id"] for r in rows if r["split"] == "valid")
    results, ok = {}, True

    def check(name, cond, **info):
        nonlocal ok
        ok &= bool(cond)
        results[name] = {"ok": bool(cond), **info}
        print(f"[{'PASS' if cond else 'FAIL'}] {name} {json.dumps(info, default=str)}", flush=True)

    # ---- 1a. old checkpoints load with the default weights
    ck_r2 = torch.load(R2, map_location="cpu", weights_only=False)
    ck_or = torch.load(ORIGINAL, map_location="cpu", weights_only=False)
    check("checkpoints without channel_weights -> (1, 1, 1)",
          channel_weights_from_checkpoint(ck_r2) == DEFAULT_CHANNEL_WEIGHTS == channel_weights_from_checkpoint(ck_or)
          and "channel_weights" not in ck_r2 and "channel_weights" not in ck_or,
          r2=channel_weights_from_checkpoint(ck_r2), original=channel_weights_from_checkpoint(ck_or))
    check("domain config of the original checkpoint unchanged (row_l2, no mask channel, no loss mask)",
          domain_config_from_checkpoint(ck_or) == {"dem_norm": "row_l2", "mask_channel": False,
                                                   "loss_mask": "none", "dem_constants": None})

    # ---- 1b / 2. real valid event with the R2 model
    device = torch.device("cuda:0")
    domain = domain_config_from_checkpoint(ck_r2)
    ds = flood_data(path_root=DATA / "valid", train=False, strategy="oneshot", T_in=1, T_out=24,
                    rain_input_scale=float(ck_r2["rain_input_scale"]), **domain)
    loaded = [Path(p).stem for p in ds.data]
    assert sorted(loaded) == valid_ids and not set(loaded) & test_ids
    model = DNO(num_channels=num_input_channels(domain["mask_channel"]), width=10, initial_step=1, pad=False,
                factor=1).to(device)
    model.load_state_dict(ck_r2["state_dict"], strict=True)
    model.eval()
    lp = LpLoss(size_average=False)
    preds = []
    with torch.no_grad():
        for i in (0, 1):
            x, y, m = ds[i]
            x, y, m = x[None].to(device), y[None].to(device), m[None].to(device)
            y = y * m  # as DNO_main
            pred = model(x).view(1, *y.shape[1:])
            preds.append((pred, y, m))
    pred, y, m = preds[0]
    old, _ = old_masked_relative_loss(lp, pred, y, m, 3)
    new_none, pn = masked_relative_loss(lp, pred, y, m, 3)
    new_111, p1 = masked_relative_loss(lp, pred, y, m, 3, channel_weights=(1.0, 1.0, 1.0))
    new_ch = masked_relative_loss(lp, pred, y, m, 3, channel_weights=None, return_channels=True)
    check("weights None / (1,1,1): loss bit-identical to the previous implementation (float32, real event)",
          old.item() == new_none.item() == new_111.item() == new_ch[0].item()
          and torch.equal(pn, p1) and torch.equal(pn, old_masked_relative_loss(lp, pred, y, m, 3)[1]),
          event=loaded[0], loss=old.item())
    check("per-channel losses average to the default loss (float32, rel. diff < 1e-6)",
          abs(new_ch[2].mean().item() - old.item()) < 1e-6 * old.item(),
          per_channel=new_ch[2].tolist(), mean=new_ch[2].mean().item())
    # float64, one event and a batch of two
    p64, y64, m64 = pred.double(), y.double(), m.double()
    lw, _ = masked_relative_loss(lp, p64, y64, m64, 3, channel_weights=W4)
    ex = explicit(p64, y64, m64, W4)
    check("weights (1, 0.25, 0.25) = explicit sum_c w_c L_c / sum_c w_c (float64, real event)",
          abs(lw.item() - ex) < 1e-12 * ex, loss=lw.item(), explicit=ex)
    pb = torch.cat([preds[0][0], preds[1][0]]).double()
    yb = torch.cat([preds[0][1], preds[1][1]]).double()
    mb = torch.cat([preds[0][2], preds[1][2]]).double()
    lwb, _ = masked_relative_loss(lp, pb, yb, mb, 3, channel_weights=W4)
    exb = explicit(pb, yb, mb, W4)
    check("weights (1, 0.25, 0.25), batch of 2: sum over the batch (LpLoss size_average=False), float64",
          abs(lwb.item() - exb) < 1e-12 * exb, loss=lwb.item(), explicit=exb)
    l111, _ = masked_relative_loss(lp, p64, y64, m64, 3, channel_weights=(1.0, 1.0, 1.0))
    ex111 = explicit(p64, y64, m64, (1.0, 1.0, 1.0))
    check("weights (1, 1, 1) = explicit mean of the three (float64)", abs(l111.item() - ex111) < 1e-12 * ex111,
          loss=l111.item(), explicit=ex111)
    # gradients flow through the weighted loss
    pg = pred.detach().clone().requires_grad_(True)
    lg, _ = masked_relative_loss(lp, pg, y, m, 3, channel_weights=W4)
    lg.backward()
    g = pg.grad[0]
    inact = ~m[0, :, :, 0, 0].bool()
    check("weighted loss: finite gradient, zero on inactive cells",
          bool(torch.isfinite(g).all()) and float(g[inact].abs().max()) == 0.0 and float(g.abs().max()) > 0)
    del model
    torch.cuda.empty_cache()

    # ---- 1c. exporter on R2 with the new code
    root = TMP / "predictions"
    out = root / "DNO" / "seed1884_demfix_r2_200epochs" / "valid"
    cmd = [sys.executable, str(REPO / "DNO/export_predictions_dno.py"), "--checkpoint", str(R2),
           "--pt-manifest", str(MANIFEST), "--predictions-root", str(root), "--run-id",
           "seed1884_demfix_r2_200epochs", "--device", "cuda", "--overwrite"]
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-800:] if r.returncode else "")
    check("exporter (new code) on R2 runs", r.returncode == 0, returncode=r.returncode)
    rep = json.loads((out / "export_report.json").read_text())
    vl = rep["valid_loss"]
    d = abs(vl["mean_relative_lp_loss_exporter_run_nvalid"] - R2_BEST)
    check("R2 export reproduces the stored best valid loss 0.29255638 (|diff| < 1e-8)", d < 1e-8,
          exporter=vl["mean_relative_lp_loss_exporter_run_nvalid"], stored=R2_BEST, abs_diff=d,
          channel_weights=vl["channel_weights"])
    names = sorted(p.name for p in R2_EXPORT.glob("*.npy"))
    same = [n for n in names if filecmp.cmp(R2_EXPORT / n, out / n, shallow=False)]
    check("R2 export bit-identical to predictions/DNO/seed1884_demfix_r2_200epochs/valid (45 .npy)",
          len(names) == 45 and len(same) == 45 and sorted(p.name for p in out.glob("*.npy")) == names,
          n_identical=len(same))
    check("exporter checks a, b, c pass", all(rep["checks"][k]["ok"] in (True, None) for k in rep["checks"]))
    byc = vl["mean_relative_lp_loss_by_channel_run_nvalid"]
    check("R2 masked valid loss by channel (mean of H, Vx, Vy = total)",
          abs(np.mean(list(byc.values())) - vl["mean_relative_lp_loss_exporter_run_nvalid"]) < 1e-6,
          H=byc["H"], Vx=byc["Vx"], Vy=byc["Vy"])
    meta = json.loads((out / "meta.json").read_text())
    check("meta.json records channel_weights [1, 1, 1] and 0 test events",
          meta["preprocessing"]["channel_weights"] == [1.0, 1.0, 1.0] and meta["test_events_loaded"] == 0)

    TMP.mkdir(parents=True, exist_ok=True)
    (TMP / "test_channel_weights.json").write_text(json.dumps({"ok": ok, "checks": results}, indent=1, default=str))
    print("ALL PASS" if ok else "SOME CHECKS FAILED", "->", TMP / "test_channel_weights.json")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
