"""Training cost probe: run DNO_main.py unchanged (same arguments, same code path) and report seconds per
training sample and peak GPU memory. Used to set the R5/R6 time limits (slurm/probe_dno_r5r6.sbatch).

    python DNO/diagnostics/probe_train_cost.py --label R5 <DNO_main.py arguments ...>

Timing: torch.optim.Adam.step is wrapped to synchronise CUDA and record a timestamp after every optimiser step
(one step = one training sample, batch 1). Seconds per training sample = median interval between consecutive
steps within the last epoch (data loading + forward + backward + step; the first interval of an epoch spans the
validation pass and is excluded). Validation: DNO_main's mean forward time per valid sample (eval_times).
Peak memory: torch.cuda.max_memory_allocated / max_memory_reserved over the whole process.
"""

from __future__ import annotations

import json
import runpy
import statistics
import sys
import time
from pathlib import Path

import torch

DNO_MAIN = Path(__file__).resolve().parents[1] / "DNO_main.py"


def main():
    argv = sys.argv[1:]
    label = "probe"
    if argv[:1] == ["--label"]:
        label, argv = argv[1], argv[2:]
    cuda = torch.cuda.is_available()
    stamps = []
    orig_step = torch.optim.Adam.step

    def timed_step(self, *a, **k):
        out = orig_step(self, *a, **k)
        if cuda:
            torch.cuda.synchronize()
        stamps.append(time.perf_counter())
        return out

    torch.optim.Adam.step = timed_step
    sys.argv = [str(DNO_MAIN)] + argv
    sys.path.insert(0, str(DNO_MAIN.parent))  # as `python DNO/DNO_main.py`: imports resolve from DNO/
    t0 = time.perf_counter()
    g = runpy.run_path(str(DNO_MAIN), run_name="__main__")
    wall = time.perf_counter() - t0
    torch.optim.Adam.step = orig_step

    ntrain, epochs = int(g["ntrain"]), len(stamps) // int(g["ntrain"])
    last = stamps[(epochs - 1) * ntrain: epochs * ntrain]
    intervals = [b - a for a, b in zip(last, last[1:])]
    s_train = statistics.median(intervals)
    s_valid = float(g["eval_times"])  # DNO_main replaces the list by its mean
    est_epoch = 210 * s_train + 45 * s_valid
    rep = {
        "label": label, "args": argv, "gpu": torch.cuda.get_device_name(0) if cuda else "cpu",
        "model_variant": g.get("model_variant"), "parameter_counts": g.get("param_counts"),
        "ntrain": ntrain, "epochs_timed": epochs, "optimizer_steps": len(stamps),
        "seconds_per_training_sample_median_last_epoch": s_train,
        "seconds_per_training_sample_min_max_last_epoch": [min(intervals), max(intervals)],
        "seconds_per_valid_sample_forward_mean": s_valid,
        "mean_train_loop_seconds_per_epoch_dno_main": float(g["train_times"]),
        "estimated_seconds_per_epoch_210_train_45_valid": est_epoch,
        "estimated_hours_200_epochs": est_epoch * 200 / 3600,
        "peak_gpu_memory_allocated_GiB": torch.cuda.max_memory_allocated() / 2**30 if cuda else None,
        "peak_gpu_memory_reserved_GiB": torch.cuda.max_memory_reserved() / 2**30 if cuda else None,
        "gpu_memory_total_GiB": torch.cuda.get_device_properties(0).total_memory / 2**30 if cuda else None,
        "wall_seconds": wall,
    }
    print("PROBE_RESULT " + json.dumps(rep), flush=True)
    print(f"[{label}] {rep['model_variant']} | {s_train:.3f} s per training sample (median, last epoch) | "
          f"{s_valid:.3f} s per valid forward | est. {est_epoch:.0f} s/epoch, "
          f"{rep['estimated_hours_200_epochs']:.2f} h for 200 epochs | peak GPU memory "
          f"{rep['peak_gpu_memory_allocated_GiB']} GiB allocated, {rep['peak_gpu_memory_reserved_GiB']} GiB reserved "
          f"of {rep['gpu_memory_total_GiB']} GiB", flush=True)


if __name__ == "__main__":
    main()
