"""Helpers of the robustness study for DNO_main.py (resume, final.json, valid RMSE_A).

The valid scores come from phd-workflows eval/valid_scoring.py, which scores every event with
eval/metrics.py evaluate_event (active mask: threshold_sensitivity.active_mask) and aggregates as
score_predictions.py; nothing is re-implemented here.
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PHD_EVAL = Path(os.environ.get("PHD_EVAL", Path.home() / "flood/01_repositories/phd-workflows/eval"))
# arguments that may differ between a run and its resumption
RESUME_IGNORED_ARGS = ("resume", "interrupt_after_epoch", "open_log", "verbose")


def import_valid_scoring(phd_eval_dir):
    """phd-workflows eval/valid_scoring module (ValidScorer, PatienceRule, mask_from_pt)."""
    d = Path(phd_eval_dir).expanduser().resolve()
    if not (d / "valid_scoring.py").is_file() or not (d / "metrics.py").is_file():
        raise FileNotFoundError(f"{d} has no valid_scoring.py / metrics.py (phd-workflows eval, branch robustness-study)")
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
    import valid_scoring  # noqa: E402

    return valid_scoring


def git_commit():
    try:
        head = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", str(REPO_ROOT), "status", "--porcelain",
                                         "--untracked-files=no"], text=True).strip()
        return head + ("-dirty" if dirty else "")
    except Exception:
        return None


def rng_state():
    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch_cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["torch_cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st):
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch_cpu"].cpu())
    if "torch_cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in st["torch_cuda"]])


def args_differences(stored: dict, new: dict) -> dict:
    keys = (set(stored) | set(new)) - set(RESUME_IGNORED_ARGS)
    return {k: (stored.get(k, "<absent>"), new.get(k, "<absent>")) for k in sorted(keys)
            if stored.get(k, "<absent>") != new.get(k, "<absent>")}


def json_safe(v):
    if isinstance(v, dict):
        return {k: json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [json_safe(x) for x in v]
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, (float, np.floating)):
        return float(v) if math.isfinite(v) else None
    if isinstance(v, np.integer):
        return int(v)
    return v


def write_final_json(path, payload: dict):
    """final.json (its presence means 'done'): written to a temporary file, then renamed."""
    path = Path(path)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(json_safe(payload), indent=2, allow_nan=False))
    os.replace(tmp, path)


def valid_event_ids(valid_dataset):
    """Event ids (PT stem) in loader order (flood_data.data is naturally sorted by limit_dataset_events)."""
    return [Path(p).stem for p in valid_dataset.data]
