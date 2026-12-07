"""Phase A tests of --dno_width, --local_branch and --local_zero_init (R5/R6 brief). Valid events only; outputs in /tmp only.

    ~/miniforge3/envs/dno/bin/python DNO/diagnostics/test_arch_flags.py

1. Backward compatibility
   a. Checkpoints without the keys (original, R1-R4) give dno_width 10, local_branch 'none' and load
      strictly into the model built from them.
   b. DNO(...) with the default arguments has the same state_dict keys, shapes and initial values (same
      seed) as the model at the previous commit (models/DNO.py before this change, read with
      `git show d3736c4:DNO/models/DNO.py`), i.e. default training starts from the same weights.
   c. The exporter (new code) on the R4 checkpoint reproduces R4's stored best valid loss (|diff| < 1e-8) and
      writes files bit-identical to predictions/DNO/seed1884_demfix_r4_hweighted_200epochs/valid/
      (export to /tmp/dno_r5r6_test/predictions, same device as the stored export: cuda).
2. Shapes and counts: forward pass on a real valid event (R4 inputs: global_active DEM, mask channel) at
   width 20 (R5) and with local_branch conv3x3 + local_zero_init (R6) gives (1, 305, 326, 24, 3), exactly 0 on
   inactive cells after the active mask; parameter counts of R4, R5, R6 in both conventions.
   Zero init: R6 at initialisation gives exactly R4's output with the same seed (torch.equal), and its
   conv2 receives a non-zero gradient (conv1's is 0 at step 0, as expected while conv2 = 0).
3. Local branch: the 3x3 (y, x) / 1 (t) kernel; two layers reach exactly the 5x5 spatial neighbourhood of a
   cell and the same time step; finite, non-zero gradients into local.*.
Exit code 1 if any check fails.
"""

from __future__ import annotations

import csv
import filecmp
import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "DNO"))
from models.DNO import DNO, LocalConvBranch  # noqa: E402
from utils25 import (DNO_ARCH_DEFAULTS, domain_config_from_checkpoint, dno_arch_from_checkpoint,  # noqa: E402
                     dno_variant_name, flood_data, num_input_channels, parameter_counts)

HOME = Path.home()
DATA = HOME / "flood/02_data/CityCAT_Winchester/pt/stockbridge_phase2plus3_300_v01"
MANIFEST = DATA / "stockbridge_phase2plus3_300_manifest.csv"
COMET = HOME / "flood/03_outputs/UrbanFloodCast/comet"
CKPTS = {
    "original": HOME / "flood/03_outputs/UrbanFloodCast/local_dno300_corrected/model.pt",
    "R1": COMET / "stockbridge_300_demfix_r1_v01/2026-12-03_11:45:24.123081_stockbridge_300_demfix_r1/model.pt",
    "R2": COMET / "stockbridge_300_demfix_r2_v01/2026-12-02_19:30:21.624745_stockbridge_300_demfix_r2/model.pt",
    "R3": COMET / "stockbridge_300_demfix_r3_v01/2026-12-05_13:33:53.646711_stockbridge_300_demfix_r3/model.pt",
    "R4": COMET / "stockbridge_300_demfix_r4_v01/2026-12-05_13:33:53.794973_stockbridge_300_demfix_r4/model.pt",
}
R4_RUN_ID = "seed1884_demfix_r4_hweighted_200epochs"
R4_EXPORT = HOME / f"flood/03_outputs/comparisons/eval_protocol/predictions/DNO/{R4_RUN_ID}/valid"
BASE_COMMIT = "d3736c4"
TMP = Path("/tmp/dno_r5r6_test")
EXPECTED_R4_ELEMENTS = 4470493


def old_dno_class():
    """DNO class of models/DNO.py at BASE_COMMIT, loaded as a module of the models package."""
    src = subprocess.run(["git", "show", f"{BASE_COMMIT}:DNO/models/DNO.py"], cwd=REPO, capture_output=True,
                         text=True, check=True).stdout
    spec = importlib.util.spec_from_loader("models.DNO_base", loader=None)
    mod = types.ModuleType(spec.name)
    mod.__package__ = "models"
    exec(compile(src, f"{BASE_COMMIT}:DNO/models/DNO.py", "exec"), mod.__dict__)
    return mod.DNO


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

    # ---- 1a. old checkpoints: defaults, strict load
    ck = {k: torch.load(p, map_location="cpu", weights_only=False) for k, p in CKPTS.items()}
    for k, c in ck.items():
        arch = dno_arch_from_checkpoint(c)
        n_in = num_input_channels(domain_config_from_checkpoint(c)["mask_channel"])
        m = DNO(num_channels=n_in, width=arch["dno_width"], initial_step=1, pad=False, factor=1,
                local_branch=arch["local_branch"])
        res = m.load_state_dict(c["state_dict"], strict=True)
        check(f"{k}: no architecture keys -> width 10, 'none'; strict load",
              arch == DNO_ARCH_DEFAULTS and "dno_width" not in c and "local_branch" not in c
              and not res.missing_keys and not res.unexpected_keys,
              n_in=n_in, **parameter_counts(m))

    # ---- 1b. default construction = previous commit (keys, shapes, initial values with the same seed)
    OldDNO = old_dno_class()
    for n_in in (5, 6):
        torch.manual_seed(1884)
        old = OldDNO(num_channels=n_in, width=10, initial_step=1, pad=False, factor=1).state_dict()
        torch.manual_seed(1884)
        new = DNO(num_channels=n_in, width=10, initial_step=1, pad=False, factor=1).state_dict()
        same = list(old) == list(new) and all(torch.equal(old[k], new[k]) for k in old)
        check(f"defaults (n_in {n_in}): state_dict keys, shapes and seeded initial values = {BASE_COMMIT}", same,
              n_keys=len(new))
    # R6 initialises the original layers exactly as R4 (local.* created last)
    torch.manual_seed(1884)
    base = DNO(num_channels=6, width=10, initial_step=1, pad=False, factor=1).state_dict()
    torch.manual_seed(1884)
    loc = DNO(num_channels=6, width=10, initial_step=1, pad=False, factor=1, local_branch="conv3x3").state_dict()
    extra = sorted(set(loc) - set(base))
    check("conv3x3: original layers initialised identically to R4; extra keys only local.*",
          all(torch.equal(base[k], loc[k]) for k in base) and all(k.startswith("local.") for k in extra),
          extra=extra)

    # ---- 2. shapes, masking and counts on a real valid event (R4 inputs)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dom = domain_config_from_checkpoint(ck["R4"])
    ds = flood_data(path_root=DATA / "valid", train=False, strategy="oneshot", T_in=1, T_out=24,
                    rain_input_scale=float(ck["R4"]["rain_input_scale"]), **dom)
    loaded = [Path(p).stem for p in ds.data]
    assert sorted(loaded) == valid_ids and not set(loaded) & test_ids
    x, y, msk = ds[0]
    x, msk = x[None].to(device), msk[None].to(device)
    counts = {}
    outs = {}
    for name, w, lb, zi in (("R4", 10, "none", False), ("R5", 20, "none", False), ("R6", 10, "conv3x3", True)):
        torch.manual_seed(1884)
        m = DNO(num_channels=6, width=w, initial_step=1, pad=False, factor=1, local_branch=lb,
                local_zero_init=zi).to(device).eval()
        counts[name] = {"dno_width": w, "local_branch": lb, "local_zero_init": zi, "variant": dno_variant_name(lb),
                        **parameter_counts(m)}
        with torch.no_grad():
            out = m(x)
        if name != "R5":
            outs[name] = out.cpu()
        pred = out.view(1, *y.shape) * msk
        inactive = ~msk[0, :, :, 0, 0].bool()
        check(f"{name} ({counts[name]['variant']}, width {w}, {lb}): output (1, 305, 326, 24, 3), "
              f"0 on inactive cells after masking, finite",
              tuple(out.shape) == (1, 305, 326, 24, 3) and float(pred[0][inactive].abs().max()) == 0.0
              and bool(torch.isfinite(out).all()) and float(pred[0][~inactive].abs().max()) > 0,
              shape=tuple(out.shape), n_inactive=int(inactive.sum()), event=loaded[0])
        del m, out, pred
        if device.type == "cuda":
            torch.cuda.empty_cache()
    check(f"R4 parameter count = {EXPECTED_R4_ELEMENTS:,} tensor elements",
          counts["R4"]["tensor_elements"] == EXPECTED_R4_ELEMENTS, **counts["R4"])
    check("R6 adds exactly two Conv3d(20, 20, (3, 3, 1)) = 7,240 parameters",
          counts["R6"]["tensor_elements"] - counts["R4"]["tensor_elements"] == 7240
          and counts["R6"]["real_parameters"] - counts["R4"]["real_parameters"] == 7240, **counts["R6"])
    check("R5 (width 20) = 17,880,403 tensor elements, 35,749,203 real parameters",
          counts["R5"]["tensor_elements"] == 17880403 and counts["R5"]["real_parameters"] == 35749203, **counts["R5"])
    check("R6 with local_zero_init: output at initialisation == R4 output, same seed (torch.equal)",
          torch.equal(outs["R4"], outs["R6"]), max_abs_diff=float((outs["R4"] - outs["R6"]).abs().max()))
    try:
        DNO(num_channels=6, width=10, initial_step=1, pad=False, factor=1, local_zero_init=True)
        raised = False
    except ValueError:
        raised = True
    check("local_zero_init without a local branch is refused", raised)

    # ---- 3. local branch receptive field and gradients
    torch.manual_seed(0)
    lb = LocalConvBranch(4).double()
    check("local branch kernels (3, 3, 1), padding (1, 1, 0)",
          all(tuple(c.weight.shape[2:]) == (3, 3, 1) and c.padding == (1, 1, 0) for c in (lb.conv1, lb.conv2)))
    z = torch.zeros(1, 4, 15, 17, 6, dtype=torch.double)
    e = z.clone()
    e[0, 1, 7, 8, 3] = 1.0
    with torch.no_grad():
        dlt = (lb(e) - lb(z)).abs().sum(1)[0]  # (y, x, t)
    nz = dlt.nonzero()
    check("local branch: an impulse at (y, x, t) changes only the 5x5 neighbourhood at the same t",
          int(nz[:, 0].min()) == 5 and int(nz[:, 0].max()) == 9 and int(nz[:, 1].min()) == 6
          and int(nz[:, 1].max()) == 10 and set(nz[:, 2].tolist()) == {3},
          y=(int(nz[:, 0].min()), int(nz[:, 0].max())), x=(int(nz[:, 1].min()), int(nz[:, 1].max())),
          t=sorted(set(nz[:, 2].tolist())))
    m = DNO(num_channels=6, width=10, initial_step=1, pad=False, factor=1, local_branch="conv3x3").to(device)
    out = m(x)
    (out.view(1, *y.shape) * msk).square().mean().backward()
    g = {k: float(p.grad.abs().max()) for k, p in m.named_parameters() if k.startswith("local.")}
    check("conv3x3: finite, non-zero gradients into local.*", all(0 < v < float("inf") for v in g.values()), **g)
    del m, out
    m = DNO(num_channels=6, width=10, initial_step=1, pad=False, factor=1, local_branch="conv3x3",
            local_zero_init=True).to(device)
    z0 = {k: float(p.abs().max()) for k, p in m.named_parameters() if k.startswith("local.conv2")}
    out = m(x)
    (out.view(1, *y.shape) * msk).square().mean().backward()
    g = {k: float(p.grad.abs().max()) for k, p in m.named_parameters() if k.startswith("local.")}
    check("zero init: conv2 = 0; conv2 gets a finite non-zero gradient (conv1's is 0 at step 0)",
          all(v == 0.0 for v in z0.values()) and g["local.conv2.weight"] > 0 and g["local.conv2.bias"] > 0
          and g["local.conv1.weight"] == 0.0 and all(v < float("inf") for v in g.values()), **g)
    del m, out
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ---- 1c. exporter (new code) on R4
    root = TMP / "predictions"
    out_dir = root / "DNO" / R4_RUN_ID / "valid"
    cmd = [sys.executable, str(REPO / "DNO/export_predictions_dno.py"), "--checkpoint", str(CKPTS["R4"]),
           "--pt-manifest", str(MANIFEST), "--predictions-root", str(root), "--run-id", R4_RUN_ID,
           "--device", "cuda", "--overwrite"]
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-800:] if r.returncode else "")
    check("exporter (new code) on R4 runs", r.returncode == 0, returncode=r.returncode)
    rep = json.loads((out_dir / "export_report.json").read_text())
    vl = rep["valid_loss"]
    best = float(ck["R4"]["best_valid_loss"])
    d = abs(vl["mean_relative_lp_loss_exporter_run_nvalid"] - best)
    check(f"R4 export reproduces the stored best valid loss {best:.8f} (|diff| < 1e-8)", d < 1e-8,
          exporter=vl["mean_relative_lp_loss_exporter_run_nvalid"], stored=best, abs_diff=d)
    names = sorted(p.name for p in R4_EXPORT.glob("*.npy"))
    same = [n for n in names if filecmp.cmp(R4_EXPORT / n, out_dir / n, shallow=False)]
    check(f"R4 export bit-identical to predictions/DNO/{R4_RUN_ID}/valid (45 .npy)",
          len(names) == 45 and len(same) == 45 and sorted(p.name for p in out_dir.glob("*.npy")) == names,
          n_identical=len(same))
    check("exporter checks a, b, c pass", all(rep["checks"][k]["ok"] in (True, None) for k in rep["checks"]))
    meta = json.loads((out_dir / "meta.json").read_text())
    check("meta.json: DNO, width 10, 'none', both parameter counts, 0 test events",
          meta["preprocessing"]["model_variant"] == "DNO" and meta["preprocessing"]["dno_width"] == 10
          and meta["preprocessing"]["local_branch"] == "none" and meta["test_events_loaded"] == 0
          and meta["preprocessing"]["parameter_counts"]["tensor_elements"] == EXPECTED_R4_ELEMENTS,
          model=meta["preprocessing"]["model"], counts=meta["preprocessing"]["parameter_counts"])

    TMP.mkdir(parents=True, exist_ok=True)
    (TMP / "test_arch_flags.json").write_text(json.dumps({"ok": ok, "counts": counts, "checks": results},
                                                         indent=1, default=str))
    print("ALL PASS" if ok else "SOME CHECKS FAILED", "->", TMP / "test_arch_flags.json")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
