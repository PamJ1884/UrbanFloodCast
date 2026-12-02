"""Phase A tests of the domain-handling options (dem_norm, mask_channel, loss_mask). Valid/train only.

    ~/miniforge3/envs/dno/bin/python DNO/diagnostics/test_demfix.py \
        --data-path ~/flood/02_data/CityCAT_Winchester/pt/stockbridge_phase2plus3_300_v01 \
        --phd-workflows ~/flood/01_repositories/phd-workflows

1. New DEM input (dem_norm=global_active): the D6 slope-sign check of
   phd-workflows/eval/diagnostics/dno_diagnostics.py (slope_sign_flips) must give 0 % flips for
   y- and x-neighbour active pairs; Pearson(raw, normalised) on active cells = 1; filled inactive
   cells within [z_min_A, z_max_A]; active mask and constants identical in every valid event.
2. Mask and loss (loss_mask=active): perturbing the prediction on inactive cells leaves
   masked_relative_loss unchanged (exactly), the masked prediction is exactly 0 there, and the loss
   equals the explicit active-only relative L2 per channel.
3. Model: with mask_channel the input has 6 channels; only the lifting layers change shape.
Exit code 1 if any check fails.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "DNO"))
from models.DNO import DNO  # noqa: E402
from utils25 import (LpLoss, dem_global_constants, flood_data, masked_relative_loss,  # noqa: E402
                     num_input_channels)

EXPECTED_ACTIVE = 32_249


def natural_first(folder: Path) -> Path:
    import re
    files = [p for p in folder.iterdir() if p.suffix.lower() == ".pt"]
    key = lambda p: tuple((0, int(t)) if t.isdigit() else (1, t.casefold()) for t in re.split(r"(\d+)", p.name))  # noqa: E731
    return sorted(files, key=lambda p: (key(p), p.name.casefold(), p.name))[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-path", type=Path, required=True)
    ap.add_argument("--phd-workflows", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("/tmp/dno_demfix/test_demfix.json"))
    args = ap.parse_args()
    root = args.data_path.expanduser()
    manifest = next(root.glob("*_manifest.csv"))
    rows = list(csv.DictReader(manifest.open()))
    test_ids = {r["event_id"] for r in rows if r["split"] == "test"}
    valid_ids = sorted(r["event_id"] for r in rows if r["split"] == "valid")
    sys.path.insert(0, str(args.phd_workflows.expanduser() / "eval" / "diagnostics"))
    from dno_diagnostics import slope_sign_flips  # the D6 check itself

    results, ok = {}, True

    def check(name, cond, **info):
        nonlocal ok
        ok &= bool(cond)
        results[name] = {"ok": bool(cond), **info}
        print(f"[{'PASS' if cond else 'FAIL'}] {name} {json.dumps(info, default=str)}")

    ref = natural_first(root / "train")
    assert ref.stem not in test_ids
    const = dem_global_constants(torch.load(ref, map_location="cpu")[..., 0, 4], expected_active=EXPECTED_ACTIVE)
    print("constants", const)

    # ---- 1. new DEM input, all 45 valid events
    ds = flood_data(path_root=root / "valid", train=False, strategy="oneshot", T_in=1, T_out=24,
                    rain_input_scale=3.6e6, dem_norm="global_active", mask_channel=True, loss_mask="active",
                    dem_constants=const)
    loaded = [Path(p).stem for p in ds.data]
    assert loaded and not set(loaded) & test_ids and sorted(loaded) == valid_ids
    zn0 = None
    for i, eid in enumerate(loaded):
        x, y, m = ds[i]
        zn = x[:, :, :, 0, 4].numpy()
        a_ch = x[:, :, :, 0, 5].numpy()
        assert np.all(zn == zn[:, :, :1]) and np.all(a_ch == a_ch[:, :, :1])
        if zn0 is None:
            zn0, A0 = zn[:, :, 0].astype(np.float64), a_ch[:, :, 0] > 0.5
        else:
            assert np.array_equal(zn[:, :, 0], zn0.astype(np.float32)) and np.array_equal(a_ch[:, :, 0] > 0.5, A0), eid
    check("same normalised DEM and mask channel in all 45 valid events", True, n_events=len(loaded))
    raw = torch.load(root / "valid" / f"{loaded[0]}.pt", map_location="cpu")[..., 0, 4].numpy().astype(np.float64)
    A = raw < raw.max()
    check("active mask = dem < dem.max(), 32,249 cells, equals mask channel",
          int(A.sum()) == EXPECTED_ACTIVE and np.array_equal(A, A0), n_active=int(A.sum()))
    flips = slope_sign_flips(raw, zn0, A)
    check("D6 slope-sign flips, y-neighbour active pairs = 0 %", flips[0]["frac_sign_flip"] == 0,
          frac=float(flips[0]["frac_sign_flip"]), n_pairs=flips[0]["n_active_pairs"])
    check("D6 slope-sign flips, x-neighbour active pairs = 0 %", flips[1]["frac_sign_flip"] == 0,
          frac=float(flips[1]["frac_sign_flip"]), n_pairs=flips[1]["n_active_pairs"])
    r = float(np.corrcoef(raw[A], zn0[A])[0, 1])
    check("Pearson(raw, normalised) on active cells = 1.0", abs(r - 1.0) < 1e-12, pearson=r)
    back = zn0 * (const["z_max_A"] - const["z_min_A"]) + const["z_min_A"]
    check("normalised active cells = (z - z_min_A)/(z_max_A - z_min_A)",
          np.allclose(back[A], raw[A], atol=1e-4), max_abs_back_m=float(np.abs(back[A] - raw[A]).max()))
    check("filled inactive cells within [z_min_A, z_max_A] (normalised in [0, 1])",
          zn0[~A].min() >= 0 and zn0[~A].max() <= 1, min=float(zn0[~A].min()), max=float(zn0[~A].max()),
          max_step_across_mask_edge_m=float(np.abs(np.diff(back, axis=0)[(A[1:] ^ A[:-1])]).max()))

    # ---- 2. mask and loss on one valid event
    x, y, m = ds[0]
    x, y, m = x[None], y[None], m[None]
    check("validity mask = active cells (inactive False in all 3 channels and 24 steps)",
          bool(m[0][~torch.from_numpy(A)].sum() == 0) and bool(m[0][torch.from_numpy(A)].all()))
    lp = LpLoss(size_average=False)
    g = torch.Generator().manual_seed(0)
    pred = torch.randn(y.shape, generator=g, dtype=torch.float32) * 0.1 + y
    loss1, mp1 = masked_relative_loss(lp, pred, y, m, 3)
    pert = pred.clone()
    inact = ~torch.from_numpy(A)
    pert[0][inact] += 5.0 * torch.randn(pert[0][inact].shape, generator=g)
    loss2, mp2 = masked_relative_loss(lp, pert, y, m, 3)
    check("loss unchanged by perturbing the prediction on inactive cells", loss1.item() == loss2.item(),
          loss=loss1.item(), loss_perturbed=loss2.item())
    check("masked prediction exactly 0 on inactive cells", bool((mp2[0][inact] == 0).all()))
    # definition check in float64 (float32 CPU norms over 2.4 M values differ by ~1e-4 relative)
    Ai = torch.from_numpy(A)
    p64, y64 = pred.double(), y.double()
    loss64, _ = masked_relative_loss(lp, p64, y64, m, 3)
    explicit = np.mean([(torch.linalg.vector_norm((p64[0][..., c] - y64[0][..., c])[Ai]) /
                         torch.linalg.vector_norm(y64[0][..., c][Ai])).item() for c in range(3)])
    check("loss = mean over H, Vx, Vy of ||e_A|| / ||y_A|| (float64)",
          abs(explicit - loss64.item()) < 1e-9 * explicit, explicit=explicit, loss=loss64.item())

    # ---- 3. model shapes
    old = torch.load(Path.home() / "flood/03_outputs/UrbanFloodCast/local_dno300_corrected/model.pt",
                     map_location="cpu", weights_only=False)["state_dict"]
    new = DNO(num_channels=num_input_channels(True), width=10, initial_step=1, pad=False, factor=1).state_dict()
    diff = {k: (tuple(old[k].shape), tuple(v.shape)) for k, v in new.items() if tuple(old[k].shape) != tuple(v.shape)}
    check("input channels with mask_channel = 6 (+3 grid = 9 into the lifting layer)",
          num_input_channels(True) == 6 and x.shape[-1] == 6, x_shape=list(x.shape))
    check("only the lifting layers fc / fc0 change shape", set(k.split(".")[0] for k in diff) <= {"fc", "fc0"},
          changed=diff, n_params_old=int(sum(v.numel() for v in old.values())),
          n_params_new=int(sum(v.numel() for v in new.values())))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"ok": ok, "constants": const, "checks": results}, indent=1, default=str))
    print("ALL PASS" if ok else "SOME CHECKS FAILED", "->", args.out)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
