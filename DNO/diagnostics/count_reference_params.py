"""Parameter counts of the reference models (U-RNN, RainMSGNN), each built and run with its own code.

    python DNO/diagnostics/count_reference_params.py --model urnn      [--out report.json]
    python DNO/diagnostics/count_reference_params.py --model rainmsgnn [--out report.json]

For each model: load the checkpoint into the model built by its own repository code (strict state_dict), run
ONE forward/backward on ONE valid event with the model's own training loss and settings read from the run's
config (U-RNN: run_one_event of scripts/train_stockbridge_urnn_mse.py, MSE on normalised depth over the run's
steps, gradient checkpointing as in the run; RainMSGNN: rollout_loss of stockbridge/train_rain_msgnn.py,
k-step rollout from T0 with k = the last stage of the run's rollout schedule), in train mode, and report

  * total parameters (tensor elements; also real parameters with complex counted twice, equal if none complex);
  * used parameters: parameters whose .grad exists after backward with a non-empty shape, and of those the
    ones with a non-zero gradient;
  * unused modules: modules whose own parameters all received no gradient, and modules with parameters that
    were never called in the forward pass (forward hooks).

Valid events only: the event is the first valid event of the PT manifest (naturally sorted) that the model's
dataset lists in its valid split (RainMSGNN: manifest ID R123_stockbridge_T000_T024 -> dataset ID R123);
asserted not to be a test event. Nothing is written except --out (checked writable before the model run;
exit code 5 if it is not, so the caller does not retry in another container).
Paths default to the Comet/workstation layout under $HOME/flood.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import torch

HOME = Path.home()
OUT_PATH_ERROR = 5  # exit code when --out cannot be written; the probe does not retry in another container
REPOS = HOME / "flood/01_repositories"
MANIFEST = HOME / ("flood/02_data/CityCAT_Winchester/pt/stockbridge_phase2plus3_300_v01/"
                   "stockbridge_phase2plus3_300_manifest.csv")
DEFAULTS = {
    "urnn": {"checkpoint": HOME / "flood/03_outputs/Stockbridge-URNN/comet/full_mse_phase2plus3_300_v01/checkpoint_best.pt",
             "data_root": HOME / "flood/02_data/CityCAT_Winchester/urnn/stockbridge_urnn_phase2plus3_300_v01"},
    "rainmsgnn": {"checkpoint": HOME / "flood/03_outputs/mSWE-GNN_Stockbridge/patch4a_300_v01/seed1884_rain10/best.pt",
                  "data_root": HOME / "flood/02_data/CityCAT_Winchester/swegnn/stockbridge_phase2plus3_300_5m_v01"},
}


def manifest_splits():
    rows = list(csv.DictReader(MANIFEST.open()))
    return ({r["event_id"] for r in rows if r["split"] == "valid"},
            {r["event_id"] for r in rows if r["split"] == "test"})


MANIFEST_SUFFIX = "_stockbridge_T000_T024"


def manifest_to_dataset_id(event_id):
    """PT-manifest ID (R123_stockbridge_T000_T024) -> RainMSGNN dataset ID (R123)."""
    if not event_id.endswith(MANIFEST_SUFFIX):
        raise ValueError(f"manifest event ID without {MANIFEST_SUFFIX!r}: {event_id!r}")
    return event_id[: -len(MANIFEST_SUFFIX)]


def local_path(p, fallback):
    """A path recorded on Comet as /mnt/nfs/home/<user>/... is $HOME/... here; fall back if absent."""
    p = Path(str(p).replace("/mnt/nfs" + str(HOME), str(HOME))) if p else None
    return p if p is not None and p.exists() else fallback


def run_urnn(ckpt_path, device, random_init=False, data_root=None, steps_override=None):
    sys.path.insert(0, str(REPOS / "Stockbridge-URNN/scripts"))
    sys.path.insert(0, str(REPOS / "Stockbridge-URNN"))
    import train_stockbridge_urnn_mse as T  # own code; also puts U-RNN/code on sys.path
    from stockbridge_urnn.dataset import StockbridgeDynamic2DFlood

    cfg_path = ckpt_path.parent / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.is_file() else {}
    data_root = data_root or local_path(cfg.get("data_root"), DEFAULTS["urnn"]["data_root"])
    use_ckpt = bool(cfg.get("use_checkpoint", True))
    steps = steps_override or [int(s) for s in cfg.get("steps", range(1, 25))]
    norm = {k: float(cfg.get(k, d)) for k, d in (("flood_max_mm", 5000.0), ("rain_max", 60.0),
                                                 ("cumsum_rain_max", 250.0))}
    model, net_cfg, _ = T.build_model(device, use_checkpoint=use_ckpt, cls_thred=0.0)
    ckpt = {} if random_init else torch.load(ckpt_path, map_location=device)
    if not random_init:
        model.load_state_dict(ckpt["model_state_dict"])

    valid_ids, test_ids = manifest_splits()
    ds = StockbridgeDynamic2DFlood(data_root=str(data_root), split="valid", duration=T.DURATION)
    names = [Path(str(n)).name for n in ds.event_names]
    assert set(names) <= valid_ids and not set(names) & test_ids, "U-RNN valid list is not the manifest valid split"
    batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)))  # as training
    inputs, label_mm = batch[0], batch[1]
    eid = Path(T.unpack_event_path(batch[2])).name
    assert eid in valid_ids and eid not in test_ids, f"refusing event {eid}"

    def step():
        loss, *_ = T.run_one_event(model=model, net_cfg=net_cfg, inputs=inputs, label_mm=label_mm, steps=steps,
                                   device=device, train_mode=True, **norm)
        loss.backward()
        return loss

    setup = {"checkpoint_epoch": ckpt.get("epoch"), "run_config": str(cfg_path) if cfg else None,
             "data_root": str(data_root), "use_checkpoint": use_ckpt, "steps": steps, **norm,
             "loss": "run_one_event: MSE on normalised depth (train_stockbridge_urnn_mse.py)"}
    return model, step, eid, setup


def run_rainmsgnn(ckpt_path, device, random_init=False, data_root=None, steps_override=None):
    sys.path.insert(0, str(REPOS / "mSWE-GNN_Stockbridge"))
    from stockbridge import dataset as sbd
    from stockbridge.rain_msgnn import RainMSGNN
    from stockbridge.train_rain_msgnn import parse_rollout_schedule, rollout_loss

    config = json.loads((ckpt_path.parent / "config_used.json").read_text())
    cargs = config["args"]
    root = data_root or local_path(cargs["dataset_root"], DEFAULTS["rainmsgnn"]["data_root"])
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    num_scales, previous_t = int(ckpt["num_scales"]), int(ckpt["previous_t"])
    dem, _ = sbd.load_static_dem(root)
    builder_cpu = sbd.StockbridgeMultiscale(dem, num_scales=num_scales, train_event_ids=config.get("train_event_ids"),
                                            previous_t=previous_t)
    builder = builder_cpu.to(device)
    model = RainMSGNN(int(ckpt["num_node_features"]), int(ckpt["num_edge_features"]), num_scales,
                      previous_t=previous_t, device=device, **ckpt["model_kwargs"]).to(device)
    if not random_init:
        model.load_state_dict(ckpt["model_state_dict"])

    valid_ids, test_ids = manifest_splits()
    valid_short = {manifest_to_dataset_id(e): e for e in valid_ids}
    test_short = {manifest_to_dataset_id(e) for e in test_ids}
    ds_valid, ds_test = set(sbd.split_event_ids(root, "valid")), set(sbd.split_event_ids(root, "test"))
    short = next(e for e in sorted(valid_short, key=sbd._natural_event_key) if e in ds_valid)
    eid = valid_short[short]
    assert eid not in test_ids and short not in test_short and short not in ds_test and short in ds_valid, \
        f"refusing event {eid}"
    ev = sbd.load_event(root, "valid", short)
    ne = sbd.node_event_to(builder_cpu.event_to_nodes(ev), device)
    k = len(steps_override) if steps_override else parse_rollout_schedule(cargs["rollout_schedule"],
                                                                          int(cargs["epochs"]))[-1]
    largs = SimpleNamespace(detach_rollout=cargs.get("detach_rollout", False),
                            loss_q_weight=float(cargs.get("loss_q_weight", 3.0)))

    def step():
        loss = rollout_loss(model, builder, ne, 0, k, largs, False)
        loss.backward()
        return loss

    setup = {"checkpoint_epoch": ckpt.get("epoch"), "dataset_root": str(root), "num_scales": num_scales,
             "previous_t": previous_t, "rollout_steps": k, "start_t": 0, "detach_rollout": largs.detach_rollout,
             "loss_q_weight": largs.loss_q_weight, "model_kwargs": ckpt["model_kwargs"],
             "loss": "rollout_loss: mean over k steps of swegnn_rmse on scale 0, where_water mask "
                     "(train_rain_msgnn.py)"}
    return model, step, eid, setup


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=("urnn", "rainmsgnn"), required=True)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--data-root", type=Path, default=None, help="override the run's dataset root")
    p.add_argument("--steps", type=lambda t: [int(v) for v in t.split(",")], default=None,
                   help="dry runs only: override the run's steps (U-RNN) / rollout length (RainMSGNN, len)")
    p.add_argument("--device", default=None, help="default: cuda:0 if available, else cpu")
    p.add_argument("--random-init", action="store_true",
                   help="dry run of the code path without the checkpoint (counts are then not the run's)")
    args = p.parse_args()
    if args.out:  # check the output path before the (slow) model run; exit code OUT_PATH_ERROR = no retry
        try:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=args.out.parent, prefix=".write_test_"):
                pass
        except OSError as e:
            print(f"Output path not writable: {args.out} ({e})", file=sys.stderr, flush=True)
            sys.exit(OUT_PATH_ERROR)
    ckpt_path = (args.checkpoint or DEFAULTS[args.model]["checkpoint"]).expanduser()
    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    t0 = time.perf_counter()
    model, step, eid, setup = (run_urnn if args.model == "urnn" else run_rainmsgnn)(ckpt_path, device,
                                                                                     args.random_init, args.data_root,
                                                                                     args.steps)
    model.train()

    called = set()
    hooks = [m.register_forward_hook(lambda mod, i, o, n=n: called.add(n)) for n, m in model.named_modules()]
    model.zero_grad(set_to_none=True)
    loss = step()
    for h in hooks:
        h.remove()

    params = dict(model.named_parameters())
    total = sum(q.numel() for q in params.values())
    total_real = sum(q.numel() * (2 if q.is_complex() else 1) for q in params.values())
    with_grad = {n: q for n, q in params.items() if q.grad is not None and q.grad.numel() > 0}
    nonzero = {n: q for n, q in with_grad.items() if bool(q.grad.detach().abs().sum() > 0)}
    no_grad_modules, never_called = [], []
    for n, m in model.named_modules():
        own = dict(m.named_parameters(recurse=False))
        n_all = sum(q.numel() for q in m.parameters())
        if own and all(q.grad is None for q in own.values()):
            no_grad_modules.append({"module": n or "<root>", "type": type(m).__name__,
                                    "own_parameters": sum(q.numel() for q in own.values())})
        if n_all and n not in called:
            never_called.append({"module": n or "<root>", "type": type(m).__name__, "parameters": n_all})
    # report only the outermost never-called modules
    never_called = [d for d in never_called
                    if not any(d["module"].startswith(o["module"] + ".") for o in never_called)]
    # normalisation scale/shift (e.g. U-RNN's LayerNorm over (C, H, W): one affine value per grid cell) vs the rest
    norm_types = (torch.nn.LayerNorm, torch.nn.GroupNorm, torch.nn.modules.batchnorm._NormBase)
    kind_of = {}
    for mn, m in model.named_modules():
        for pn, _ in m.named_parameters(recurse=False):
            kind_of[f"{mn}.{pn}" if mn else pn] = "norm_affine" if isinstance(m, norm_types) else "weights"
    by_kind = {kd: {"total": sum(q.numel() for k, q in params.items() if kind_of[k] == kd),
                    "with_gradient": sum(q.numel() for k, q in with_grad.items() if kind_of[k] == kd),
                    "nonzero_gradient": sum(q.numel() for k, q in nonzero.items() if kind_of[k] == kd)}
               for kd in ("weights", "norm_affine")}
    rep = {
        "model": args.model, "checkpoint": None if args.random_init else str(ckpt_path),
        "random_init": args.random_init, "device": str(device),
        "valid_event": eid, "test_events_loaded": 0, "loss_value": float(loss.detach()), **setup,
        "total_parameters": total, "total_real_parameters_complex_counted_twice": total_real,
        "parameters_with_gradient": sum(q.numel() for q in with_grad.values()),
        "parameters_with_nonzero_gradient": sum(q.numel() for q in nonzero.values()),
        "parameter_tensors": len(params), "parameter_tensors_with_gradient": len(with_grad),
        "parameter_tensors_without_gradient": sorted(set(params) - set(with_grad)),
        "parameter_tensors_zero_gradient": sorted(set(with_grad) - set(nonzero)),
        "by_top_module": {
            top: {"total": sum(q.numel() for k, q in params.items() if k.split(".")[0] == top),
                  "with_gradient": sum(q.numel() for k, q in with_grad.items() if k.split(".")[0] == top),
                  "nonzero_gradient": sum(q.numel() for k, q in nonzero.items() if k.split(".")[0] == top)}
            for top in dict.fromkeys(k.split(".")[0] for k in params)},
        "by_kind": by_kind,
        "modules_without_gradient": no_grad_modules,
        "modules_never_called": never_called,
        "seconds": time.perf_counter() - t0,
    }
    print("REF_PARAMS " + json.dumps(rep, default=str), flush=True)
    print(f"[{args.model}] event {eid} | total {total:,} | with gradient {rep['parameters_with_gradient']:,} | "
          f"non-zero gradient {rep['parameters_with_nonzero_gradient']:,} | modules without gradient "
          f"{len(no_grad_modules)} | modules never called {len(never_called)}", flush=True)
    for top, c in rep["by_top_module"].items():
        print(f"  {top}: total {c['total']:,} | with gradient {c['with_gradient']:,} | non-zero {c['nonzero_gradient']:,}")
    for kd, c in by_kind.items():
        print(f"  [{kd}] total {c['total']:,} | with gradient {c['with_gradient']:,} | non-zero {c['nonzero_gradient']:,}")
    if rep["parameter_tensors_zero_gradient"]:
        print(f"  zero-gradient tensors: {rep['parameter_tensors_zero_gradient']}")
    for d in never_called:
        print(f"  never called: {d['module']} ({d['type']}, {d['parameters']:,} parameters)")
    for d in no_grad_modules:
        print(f"  no gradient: {d['module']} ({d['type']}, {d['own_parameters']:,} own parameters)")
    if args.out:
        try:
            args.out.write_text(json.dumps(rep, indent=1, default=str))
        except OSError as e:
            print(f"Output path not writable: {args.out} ({e})", file=sys.stderr, flush=True)
            sys.exit(OUT_PATH_ERROR)


if __name__ == "__main__":
    main()
