
import datetime
import os
import random
import re
import time
from pathlib import Path

try:
    from models.FNO import FNO2d, FNO3d
except ImportError as exc:
    FNO2d = FNO3d = None
    FNO_IMPORT_ERROR = exc
else:
    FNO_IMPORT_ERROR = None

try:
    from models.Unet import UNet2d, UNet3d
except ImportError as exc:
    UNet2d = UNet3d = None
    UNET_IMPORT_ERROR = exc
else:
    UNET_IMPORT_ERROR = None

# from models.GFNO_steerable import GFNO2d_steer
# from models.Unet import Unet_Rot, Unet_Rot_M, Unet_Rot_3D
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import imageio
import pandas as pd
from models.DNO import DNO # DNO-3
# from models.DNO_4 import DNO  # DNO-4
# from models.DNO_5 import DNO  # DNO-5


from utils25 import flood_data, LpLoss, nse, corr, critical_success_index
from utils25 import (DEM_NORMS, LOSS_MASKS, dem_global_constants, masked_relative_loss,
                     num_input_channels)
from utils25 import CHANNEL_NAMES, DEFAULT_CHANNEL_WEIGHTS, parse_channel_weights
from utils25 import DNO_ARCH_DEFAULTS, dno_variant_name, parameter_counts

import scipy
import numpy as np
from timeit import default_timer
import argparse
from torch.utils.tensorboard import SummaryWriter
import torch
import h5py
import xarray as xr
from tqdm import tqdm
from openpyxl import load_workbook
torch.set_num_threads(1)

if torch.cuda.is_available():
    device = torch.device('cuda:0')
else:
    device = torch.device('cpu')


def natural_sort_key(path_value):
    """Return a deterministic natural-sort key for a PT filename or path."""

    return tuple(
        (0, int(part)) if part.isdigit() else (1, part.casefold())
        for part in re.split(r"(\d+)", Path(path_value).name)
    )


def naturally_sorted_pt_files(split_path):
    """Return naturally sorted PT files from one dataset split."""

    pt_files = sorted(
        (
            path
            for path in split_path.iterdir()
            if path.is_file() and path.suffix.lower() == ".pt"
        ),
        key=lambda path: (natural_sort_key(path), path.name.casefold(), path.name),
    )
    if not pt_files:
        raise FileNotFoundError(f"No .pt files found in dataset directory: {split_path}")
    return pt_files


def inspect_split_tensor(split_name, split_path, expected_timesteps, expected_channels):
    """Validate the first naturally sorted tensor in a split and return its shape."""

    tensor_path = naturally_sorted_pt_files(split_path)[0]
    try:
        tensor = torch.load(tensor_path, map_location="cpu")
    except Exception as exc:
        raise ValueError(
            f"Could not load first {split_name} tensor {tensor_path}: {exc}"
        ) from exc
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(
            f"First {split_name} PT object is not a torch.Tensor: {tensor_path}"
        )
    if tensor.ndim != 4:
        raise ValueError(
            f"First {split_name} tensor must have rank 4 [Sy, Sx, time, channels]: "
            f"{tensor_path} has shape {tuple(tensor.shape)}"
        )
    if tensor.dtype != torch.float32:
        raise ValueError(
            f"First {split_name} tensor must use torch.float32: "
            f"{tensor_path} uses {tensor.dtype}"
        )
    if tensor.shape[0] <= 0 or tensor.shape[1] <= 0:
        raise ValueError(
            f"First {split_name} tensor has non-positive spatial dimensions: "
            f"{tensor_path} has shape {tuple(tensor.shape)}"
        )
    if tensor.shape[2] != expected_timesteps:
        raise ValueError(
            f"First {split_name} tensor must contain exactly {expected_timesteps} "
            f"timesteps: {tensor_path} has {tensor.shape[2]}"
        )
    if tensor.shape[3] != expected_channels:
        raise ValueError(
            f"First {split_name} tensor must contain exactly {expected_channels} "
            f"channels: {tensor_path} has {tensor.shape[3]}"
        )
    if not bool(torch.isfinite(tensor).all().item()):
        raise ValueError(f"First {split_name} tensor contains non-finite values: {tensor_path}")
    return tensor_path, tuple(tensor.shape)


def limit_dataset_events(dataset, requested_count, split_name):
    """Limit a flood_data instance to its first naturally sorted event paths."""

    sorted_paths = sorted(
        dataset.data,
        key=lambda path: (natural_sort_key(path), str(path).casefold(), str(path)),
    )
    available_count = len(sorted_paths)
    selected_count = (
        available_count
        if requested_count <= 0
        else min(requested_count, available_count)
    )
    dataset.data = sorted_paths[:selected_count]
    print(
        f"{split_name} event files: requested={requested_count}, "
        f"available={available_count}, selected={selected_count}"
    )
    return selected_count

def get_eval_pred(model, x, strategy, T, times):

    if strategy == "oneshot":
        pred = model(x)
    else:

        for t in range(T):
            t1 = default_timer()
            im = model(x)
            times.append(default_timer() - t1)
            if t == 0:
                pred = im
            else:
                pred = torch.cat((pred, im), -2)
            if strategy == "markov":
                x = im
            else:
                x = torch.cat((x[..., 1:, :], im), dim=-2)

    return pred

################################################################
# configs
################################################################

parser = argparse.ArgumentParser()

parser.add_argument("--results_path", type=str, default="Path/Results/", help="path to store results")
parser.add_argument("--suffix", type=str, default="seed1", help="suffix to add to the results path")
parser.add_argument("--txt_suffix", type=str, default="Flood_DNO_Layers_oneset_seed1_t5", help="suffix to add to the results txt")
parser.add_argument("--super", type=str, default='False', help="enable superres testing")
parser.add_argument("--verbose",type=str, default='True')

parser.add_argument("--T", type=int, default=24, help="number of timesteps to predict")
parser.add_argument("--ntrain", type=int, default=100, help="training sample size")
parser.add_argument("--nvalid", type=int, default=13, help="valid sample size")
parser.add_argument("--ntest", type=int, default=12, help="test sample size")
parser.add_argument("--nsuper", type=int, default=None)
parser.add_argument("--seed", type=int, default=1)

parser.add_argument("--model_type", type=str, default='DNO')
parser.add_argument("--depth", type=int, default=4)
parser.add_argument("--modes", type=int, default=12)
parser.add_argument("--width", type=int, default=20)
parser.add_argument("--Gwidth", type=int, default=10, help="hidden dimension of equivariant layers if model_type=hybrid")
parser.add_argument("--n_equiv", type=int, default=3, help="number of equivariant layers if model_type=hybrid")
parser.add_argument("--reflection", action="store_true", help="symmetry group p4->p4m for data augmentation")
parser.add_argument("--grid", type=str, default=None, help="[symmetric, cartesian, None]")

parser.add_argument("--epochs", type=int, default=100)
parser.add_argument("--early_stopping", type=int, default=50, help="stop if validation error does not improve for successive epochs")
parser.add_argument("--batch_size", type=int, default=1)
parser.add_argument("--learning_rate", type=float, default=0.001)
parser.add_argument("--step", action="store_true", help="use step scheduler")
parser.add_argument("--gamma", type=float, default=0.5, help="gamma for step scheduler")
parser.add_argument("--step_size", type=int, default=None, help="step size for step scheduler")
parser.add_argument("--lmbda", type=float, default=0.0001, help="weight decay for adam")
parser.add_argument("--strategy", type=str, default="oneshot", help="markov, recurrent or oneshot")
parser.add_argument("--time_pad", action="store_true", help="pad the time dimension for strategy=oneshot")
parser.add_argument("--noise_std", type=float, default=0.00, help="amount of noise to inject for strategy=markov")
parser.add_argument(
    "--rain_input_scale", "--rain-input-scale",
    type=float,
    default=1.0,
    help="Multiplier applied to raw rainfall before log(1+p/0.01)/10. 1.0 = original behaviour; "
         "use 3.6e6 for tensors storing rainfall in m/s (converts to mm/h). Saved in the checkpoint.",
)
parser.add_argument(
    "--data_path",
    type=str,
    required=True,
    help="Root directory containing train, valid, and test PT folders",
)
# Domain handling (defaults = original behaviour; values are saved in the checkpoint)
parser.add_argument("--dem_norm", choices=DEM_NORMS, default="row_l2",
                    help="row_l2: torch.nn.functional.normalize(z) as in the original code (divides each grid row by "
                         "its L2 norm along x); global_active: inactive cells (dem == dem.max()) filled with the "
                         "nearest active elevation, then one min-max pair computed on the active cells")
parser.add_argument("--mask_channel", action="store_true",
                    help="add the active mask (1 active / 0 inactive) as an extra input channel")
parser.add_argument("--loss_mask", choices=LOSS_MASKS, default="none",
                    help="active: loss per channel over active cells only and prediction * mask (exact 0 on "
                         "inactive cells) in training, validation and inference")
parser.add_argument("--skip_test_eval", action="store_true",
                    help="never load the test split (no inspection, no dataset, no test metrics)")
parser.add_argument("--lr_schedule_epochs", type=int, default=None,
                    help="cosine schedule length in epochs (T_max = this * batches per epoch, stepped per "
                         "batch); default: --epochs, i.e. the learning rate reaches 0 at the last batch")
parser.add_argument("--open_log", type=str, default=None,
                    help="write the path of every .pt file opened by this process to this file")
parser.add_argument("--expected_active", type=int, default=None,
                    help="assert this number of active cells when computing the global DEM constants")
parser.add_argument("--channel_weights", type=str, default="1,1,1",
                    help="weights w_H,w_Vx,w_Vy of the per-channel relative Lp losses, combined as "
                         "sum_c w_c L_c / sum_c w_c in training and in the validation loss that selects the "
                         "checkpoint; default 1,1,1 = the original mean of the three")
parser.add_argument("--dno_width", type=int, default=DNO_ARCH_DEFAULTS["dno_width"],
                    help="DNO channel width; every layer size is a multiple of it; default 10 = the original "
                         "(the older --width flag is used by FNO2d/FNO3d only)")
parser.add_argument("--local_branch", choices=("none", "conv3x3"), default=DNO_ARCH_DEFAULTS["local_branch"],
                    help="conv3x3: residual block of two 3x3 (y, x) convolutions on the full-resolution "
                         "features before fc1 (modified architecture, 'DNO-local'); none = the original DNO")
parser.add_argument("--local_zero_init", action="store_true",
                    help="with --local_branch conv3x3: initialise the second 3x3 convolution to 0, so the "
                         "model starts as exactly the DNO without the branch; default off")
# Robustness study (defaults = original behaviour; every value is stored in the checkpoints)
parser.add_argument("--select_metric", choices=("valid_loss", "rmse_a"), default="valid_loss",
                    help="valid_loss (original): best checkpoint on the valid loss, early stopping when "
                         "ep - best_epoch > --early_stopping. rmse_a: every epoch the mean valid RMSE_A of H "
                         "(phd-workflows eval/metrics.py via eval/valid_scoring.py, as score_predictions.py on the "
                         "exported predictions) selects the best checkpoint (lowest seen); patience "
                         "(--early_stopping) resets only when RMSE_A < ref * (1 - --min_delta_rel)")
parser.add_argument("--min_delta_rel", type=float, default=0.0,
                    help="with --select_metric rmse_a: relative improvement that resets the patience counter")
parser.add_argument("--run_dir", type=str, default=None,
                    help="exact output folder (default: <results_path>/<timestamp>_<suffix>, the original). "
                         "With it, checkpoint_last.pt is written every epoch and final.json at the end")
parser.add_argument("--resume", action="store_true",
                    help="with --run_dir: continue from <run_dir>/checkpoint_last.pt (model, optimizer, scheduler, "
                         "RNG, early-stopping state); refused if any other argument differs. Without "
                         "checkpoint_last.pt the run starts from scratch")
parser.add_argument("--phd_eval_dir", type=str, default=None,
                    help="phd-workflows eval folder (default: $PHD_EVAL or ~/flood/01_repositories/phd-workflows/eval)")
parser.add_argument("--lr_schedule_end", choices=("continue", "hold", "stop"), default="continue",
                    help="what happens when the cosine schedule (--lr_schedule_epochs) ends. continue (original): "
                         "PyTorch's CosineAnnealingLR is periodic, so the lr rises again after T_max. hold: the lr is "
                         "held at its final value (0) and, with --select_metric rmse_a, patience counts only after the "
                         "schedule has ended. stop: lr held, patience never counts, and the run stops after the last "
                         "epoch of the schedule (stop reason schedule_end); the best checkpoint is still the best "
                         "epoch seen")
parser.add_argument("--interrupt_after_epoch", type=int, default=0,
                    help="tests only: leave after this many epochs (0-based ep + 1) as a time-out would")

args = parser.parse_args()
channel_weights = parse_channel_weights(args.channel_weights, 3)
if args.strategy == "recurrent" and tuple(channel_weights) != DEFAULT_CHANNEL_WEIGHTS:
    raise NotImplementedError("--channel_weights is implemented for the non-recurrent strategies only")

_t_script0 = time.time()
if args.resume and not args.run_dir:
    parser.error("--resume needs --run_dir")
if args.min_delta_rel and args.select_metric != "rmse_a":
    parser.error("--min_delta_rel needs --select_metric rmse_a")
if args.lr_schedule_end != "continue" and args.step:
    parser.error("--lr_schedule_end hold/stop applies to the cosine schedule (not --step)")
if args.lr_schedule_end == "hold" and args.select_metric != "rmse_a":
    parser.error("--lr_schedule_end hold needs --select_metric rmse_a (patience after the schedule)")
if args.select_metric == "rmse_a" and args.strategy != "oneshot":
    raise NotImplementedError("--select_metric rmse_a is implemented for strategy=oneshot only")
_resume_path = Path(args.run_dir) / "checkpoint_last.pt" if args.run_dir else None
_resuming = bool(args.resume and _resume_path.is_file())
if args.run_dir and not _resuming and Path(args.run_dir).is_dir() and any(Path(args.run_dir).iterdir()):
    raise SystemExit(f"--run_dir {args.run_dir} is not empty and has no checkpoint_last.pt to resume from "
                     "(or --resume was not given); refusing to overwrite")

if args.open_log:
    import sys as _sys
    _open_log = open(args.open_log, "a" if _resuming else "w", buffering=1)

    def _log_pt_opens(event, event_args):
        if event == "open" and event_args and str(event_args[0]).lower().endswith(".pt"):
            _open_log.write(f"{event_args[0]}\n")

    _sys.addaudithook(_log_pt_opens)

assert args.model_type in ["FNO2d", "FNO2d_aug",
                           "FNO3d", "FNO3d_aug",
                           "UNet2d", "UNet3d", "DNO"], f"Invalid model type {args.model_type}"
assert args.strategy in ["teacher_forcing", "markov", "recurrent", "oneshot"], "Invalid training strategy"

torch.manual_seed(args.seed)
np.random.seed(args.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(args.seed)
random.seed(args.seed)

data_aug = "aug" in args.model_type

data_root = Path(args.data_path).expanduser().resolve()

if not data_root.is_dir():
    raise FileNotFoundError(
        f"Dataset root directory not found: {data_root}"
    )

Path_train = data_root / "train"
Path_valid = data_root / "valid"
Path_test = data_root / "test"

split_paths = {"train": Path_train, "valid": Path_valid}
if not args.skip_test_eval:
    split_paths["test"] = Path_test
for split_name, split_path in split_paths.items():
    if not split_path.is_dir():
        raise FileNotFoundError(
            f"Missing '{split_name}' dataset directory: {split_path}"
        )

# FNO data specs
S = 64 # spatial res
S_super = 4 * S # super spatial res
T_in = 1 # number of input times
T = args.T
T_super = 4 * T # prediction temporal super res
d = 2 # spatial res
pt_channels = 5  # channels stored in the PT files: H, Vx, Vy, rainfall, DEM
num_channels = num_input_channels(args.mask_channel)  # model input channels (5, or 6 with --mask_channel)
num_channels_y = 3

reference_tensors = {}
for split_name, split_path in split_paths.items():
    reference_tensors[split_name] = inspect_split_tensor(
        split_name,
        split_path,
        expected_timesteps=T_in + T,
        expected_channels=pt_channels,
    )

train_reference_path, inferred_shape = reference_tensors["train"]
for split_name in [s for s in ("valid", "test") if s in reference_tensors]:
    split_path, split_shape = reference_tensors[split_name]
    if split_shape != inferred_shape:
        raise ValueError(
            f"First train, valid, and test tensors must have identical full shapes: "
            f"train {train_reference_path} has {inferred_shape}, "
            f"{split_name} {split_path} has {split_shape}"
        )

Sy, Sx = inferred_shape[:2]
print("Startup data summary")
print(f"  device: {device}")
print(f"  inferred tensor shape [Sy, Sx, time, channels]: {inferred_shape}")
print(f"  Sy: {Sy}")
print(f"  Sx: {Sx}")
print(f"  T_in: {T_in}")
print(f"  T_out: {T}")
print(f"  channels: {num_channels}")
print(f"  rain_input_scale: {args.rain_input_scale:g}")

# adjust data specs based on model type and data path
threeD = args.model_type in ["FNO3d",
                             "Unet_Rot_3D", "DNO", "UNet3d"]
swe = False
rdb = False
grid_type = "cartesian"
if args.grid:
    grid_type = args.grid
    assert grid_type in ['symmetric', 'cartesian', 'None']


time_modes = None
time1 = args.strategy == "oneshot" # perform convolutions in space-time
if time1 and not args.time_pad:
    time_modes = 5 if swe else 8 # 6 is based on T=10
elif time1 and swe:
    time_modes = 8

modes = args.modes
width = args.width
n_layer = args.depth
batch_size = args.batch_size

epochs = args.epochs # 500
learning_rate = args.learning_rate
scheduler_step = args.step_size
scheduler_gamma = args.gamma # for step scheduler

initial_step = 1 if args.strategy == "markov" else T_in

if args.run_dir:
    root = str(Path(args.run_dir))
    os.makedirs(root, exist_ok=True)
else:
    root = args.results_path + f"/{'_'.join(str(datetime.datetime.now()).split())}"
    if args.suffix:
        root += "_" + args.suffix
path_model = os.path.join(root, 'model.pt')
writer = SummaryWriter(root)

################################################################
# Model init
################################################################
if args.model_type in ["FNO2d", "FNO2d_aug"]:
    if FNO2d is None:
        raise ImportError("FNO2d is unavailable") from FNO_IMPORT_ERROR
    model = FNO2d(num_channels=num_channels, initial_step=initial_step, modes1=modes, modes2=modes, width=width,
                  grid_type=grid_type).to(device)
elif args.model_type in ["FNO3d", "FNO3d_aug"]:
    if FNO3d is None:
        raise ImportError("FNO3d is unavailable") from FNO_IMPORT_ERROR
    modes3 = time_modes if time_modes else modes
    model = FNO3d(num_channels=num_channels, initial_step=initial_step, modes1=modes, modes2=modes, modes3=modes3,
                  width=width, time=time1, time_pad=args.time_pad).to(device)
elif args.model_type == "DNO":
    model = DNO(num_channels=num_channels, width=args.dno_width, initial_step=initial_step, pad=args.time_pad, factor=1,
                local_branch=args.local_branch, local_zero_init=args.local_zero_init).to(device)
elif args.model_type == "UNet3d":
    if UNet3d is None:
        raise ImportError("UNet3d is unavailable") from UNET_IMPORT_ERROR
    model = UNet3d(in_channels=initial_step * num_channels, out_channels=num_channels_y, init_features=32,
                   grid_type=grid_type, time=time1).to(device)
else:
    raise NotImplementedError("Model not recognized")

################################################################
# load data
# Input: DEM/Initial conditions/Rainfall/coords
################################################################
full_data = None # for superres
# SR dataset
dem_tif_path = 'Path/to/moa_bottom.tif'
man_path = 'Path/to/moa_rough.tif'



# Global DEM constants (only for --dem_norm global_active): computed once from the first naturally
# sorted train file; every event is checked against them (same active mask and DEM range).
dem_constants = None
if args.dem_norm == "global_active":
    _dem_ref_path = naturally_sorted_pt_files(Path_train)[0]
    _dem_ref = torch.load(_dem_ref_path, map_location="cpu")[..., 0, 4]
    dem_constants = dem_global_constants(_dem_ref, expected_active=args.expected_active)
    dem_constants["reference_file"] = _dem_ref_path.name
    print(f"  global DEM constants: {dem_constants}")
domain_kwargs = dict(dem_norm=args.dem_norm, mask_channel=args.mask_channel, loss_mask=args.loss_mask,
                     dem_constants=dem_constants)
print(f"  dem_norm: {args.dem_norm} | mask_channel: {args.mask_channel} | loss_mask: {args.loss_mask} | "
      f"skip_test_eval: {args.skip_test_eval}")

train_data = flood_data(path_root=Path_train, strategy=args.strategy, T_in=T_in, T_out=T, std=args.noise_std,
                        rain_input_scale=args.rain_input_scale, **domain_kwargs)
train_event_count = limit_dataset_events(train_data, args.ntrain, "train")
ntrain = len(train_data)
print('ntrain dataset samples', ntrain)
valid_data = flood_data(path_root=Path_valid, train=False, strategy=args.strategy, T_in=T_in, T_out=T,
                        rain_input_scale=args.rain_input_scale, **domain_kwargs)
valid_event_count = limit_dataset_events(valid_data, args.nvalid, "valid")
nvalid = len(valid_data)
print('nvalid dataset samples', nvalid)
if args.skip_test_eval:
    test_data = test_loader = None
    test_event_count = ntest = 0
    print('test split skipped (--skip_test_eval): no test file is listed or loaded')
else:
    test_data = flood_data(path_root=Path_test, train=False, strategy=args.strategy, T_in=T_in, T_out=T,
                           rain_input_scale=args.rain_input_scale, **domain_kwargs)
    test_event_count = limit_dataset_events(test_data, args.ntest, "test")
    ntest = len(test_data)
    print('ntest dataset samples', ntest)
print(
    f"Selected event files: train={train_event_count}, "
    f"valid={valid_event_count}, test={test_event_count}"
)

train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, shuffle=True)
valid_loader = torch.utils.data.DataLoader(valid_data, batch_size=batch_size, shuffle=False)
if not args.skip_test_eval:
    test_loader = torch.utils.data.DataLoader(test_data, batch_size=batch_size, shuffle=False)

################################################################
# training and evaluation
################################################################
complex_ct = sum(par.numel() * (1 + par.is_complex()) for par in model.parameters())
real_ct = sum(par.numel() for par in model.parameters())
if args.verbose:
    print(f"{args.model_type}; # Params: complex count {complex_ct}, real count: {real_ct}")
writer.add_scalar("Parameters/Complex", complex_ct)
writer.add_scalar("Parameters/Real", real_ct)
model_variant = dno_variant_name(args.local_branch) if args.model_type == "DNO" else args.model_type
param_counts = parameter_counts(model)
print(f"{model_variant} (dno_width {args.dno_width}, local_branch {args.local_branch}, "
      f"local_zero_init {args.local_zero_init}): "
      f"{param_counts['tensor_elements']:,} tensor elements (complex counted once), "
      f"{param_counts['real_parameters']:,} real parameters (complex counted twice)", flush=True)

optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=args.lmbda)
# optimizer = fine_tune_fc1(model=model, learning_rate=learning_rate)
if args.step:
    assert args.step_size is not None, "step_size is None"
    assert scheduler_gamma is not None, "gamma is None"
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=scheduler_gamma)
else:
    lr_schedule_epochs = args.lr_schedule_epochs if args.lr_schedule_epochs is not None else epochs
    num_training_steps = lr_schedule_epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_training_steps)
    print(f"  cosine LR: T_max = {lr_schedule_epochs} epochs x {len(train_loader)} batches = "
          f"{num_training_steps} scheduler steps (one per batch); lr reaches 0 at the last batch of epoch "
          f"{lr_schedule_epochs - 1}")

lploss = LpLoss(size_average=False)

best_valid = float("inf")

# ---- robustness study: valid RMSE_A, patience rule, resume ------------------------------------------
import json
import robustness_utils as RU

valid_ids = RU.valid_event_ids(valid_data)
scorer = rule = None
if args.select_metric == "rmse_a":
    VS = RU.import_valid_scoring(args.phd_eval_dir or RU.DEFAULT_PHD_EVAL)
    _mask_ref = VS.mask_from_pt(valid_data.data[0])  # threshold_sensitivity.active_mask of the first valid event
    scorer = VS.ValidScorer(_mask_ref)
    rule = VS.PatienceRule(args.early_stopping, args.min_delta_rel)
    print(f"  select_metric rmse_a: {int(_mask_ref.sum())} active cells (threshold_sensitivity.active_mask of "
          f"{Path(valid_data.data[0]).name}); patience {args.early_stopping}, min_delta_rel {args.min_delta_rel}, "
          f"cap {epochs} epochs", flush=True)
start_ep = 0
stop_reason = None
_resumed_state = None
_segments = []  # one entry per process (start, resume): wall seconds, GPU peak, commit
_valid_hist = {}  # ep -> valid summary (rmse_a mode), kept in checkpoint_last
if _resuming:
    _resumed_state = torch.load(_resume_path, map_location=device)
    _diff = RU.args_differences(_resumed_state["args"], vars(args))
    if _diff:
        raise SystemExit(f"--resume refused: arguments differ from {_resume_path}: {_diff}")
    model.load_state_dict(_resumed_state["state_dict"])
    optimizer.load_state_dict(_resumed_state["optimizer_state_dict"])
    scheduler.load_state_dict(_resumed_state["scheduler_state_dict"])
    start_ep = _resumed_state["epoch"] + 1
    best_valid = _resumed_state["best_valid"]
    best_epoch = _resumed_state["best_epoch"]
    _segments = list(_resumed_state["segments"])
    _valid_hist = dict(_resumed_state["valid_history"])
    stop_reason = _resumed_state.get("stop_reason")
    if rule is not None:
        rule.load_state_dict(_resumed_state["patience_rule"])
    print(f"  resumed from {_resume_path}: epoch {_resumed_state['epoch']} done, best epoch {best_epoch}, "
          f"stop_reason {stop_reason}", flush=True)

x_train, y_train, _ = next(iter(train_loader))
x = x_train.to(device)
y = y_train.to(device)
x_valid, y_valid, _ = next(iter(valid_loader))
if args.verbose:
    print(f"{args.model_type}; Input shape: {x.shape}, Target shape: {y.shape}")
if args.strategy == "oneshot":
    assert x_train[0].shape == torch.Size([Sy, Sx, T, T_in, num_channels]), x_train[0].shape
    assert y_train[0].shape == torch.Size([Sy, Sx, T, num_channels_y]), y_train[0].shape
    assert x_valid[0].shape == torch.Size([Sy, Sx, T, T_in, num_channels]), x_valid[0].shape
    assert y_valid[0].shape == torch.Size([Sy, Sx, T, num_channels_y]), y_valid[0].shape
elif args.strategy == "markov":
    assert x_train[0].shape == torch.Size([Sy, Sx, 1, num_channels]), x_train[0].shape
    assert y_train[0].shape == torch.Size([Sy, Sx, num_channels_y]), y_train[0].shape
    assert x_valid[0].shape == torch.Size([Sy, Sx, 1, num_channels]), x_valid[0].shape
    assert y_valid[0].shape == torch.Size([Sy, Sx, T, num_channels_y]), y_valid[0].shape
else: # strategy == recurrent or teacher_forcing
    assert x_train[0].shape == torch.Size([Sy, Sx, T_in, num_channels]), x_train[0].shape
    assert x_valid[0].shape == torch.Size([Sy, Sx, T_in, num_channels]), x_valid[0].shape
    assert y_valid[0].shape == torch.Size([Sy, Sx, T, num_channels_y]), y_valid[0].shape
    if args.strategy == "recurrent":
        assert y_train[0].shape == torch.Size([Sy, Sx, T, num_channels_y]), y_train[0].shape
    else: # strategy == teacher_forcing
        assert y_train[0].shape == torch.Size([Sy, Sx, num_channels_y]), y_train[0].shape

model.eval()
start = default_timer()
if args.verbose:
    print("Training...")
step_ct = 0
train_times = []
eval_times = []
_txt_suffix = f"_{args.txt_suffix}" if args.txt_suffix else ""
path_valid_channels = os.path.join(root, f"valid_loss_per_channel{_txt_suffix}.csv")
best_valid_by_channel = None
if _resuming:
    # keep the rows of the epochs in checkpoint_last.pt (a row written after it is dropped)
    with open(path_valid_channels) as _fc:
        _lines = _fc.read().splitlines()
    _kept = [_lines[0]] + [l for l in _lines[1:] if int(l.split(",")[0]) < start_ep]
    with open(path_valid_channels, "w") as _fc:
        _fc.write("\n".join(_kept) + "\n")
    step_ct = _resumed_state["step_ct"]
    train_times = list(_resumed_state["train_times"])
    best_valid_by_channel = _resumed_state["best_valid_by_channel"]
    train_l2, valid_l2 = _resumed_state["train_l2"], _resumed_state["valid_l2"]
    valid_by_channel = _resumed_state["valid_by_channel"]
    ep = _resumed_state["epoch"]
    RU.set_rng_state(_resumed_state["rng_state"])  # last: everything above may have used the RNG
else:
    with open(path_valid_channels, "w") as _fc:
        _fc.write("epoch,train_loss,valid_loss," + ",".join(f"valid_loss_{c}" for c in CHANNEL_NAMES) + "\n")
if args.select_metric == "rmse_a":
    path_valid_scores = os.path.join(root, f"valid_scores{_txt_suffix}.csv")
    _score_cols = ["epoch", "train_loss", "valid_loss", "valid_rmse_a", "valid_rmse_a_pooled", "valid_csi_0.05",
                   "valid_csi_0.3", "valid_pod_0.05", "valid_far_0.05", "lr", "best_epoch", "best_rmse_a",
                   "epochs_since_improvement", "epoch_seconds", "gpu_peak_mb"]
    if _resuming:
        with open(path_valid_scores) as _fc:
            _lines = _fc.read().splitlines()
        with open(path_valid_scores, "w") as _fc:
            _fc.write("\n".join([_lines[0]] + [l for l in _lines[1:] if int(l.split(",")[0]) < start_ep]) + "\n")
    else:
        with open(path_valid_scores, "w") as _fc:
            _fc.write(",".join(_score_cols) + "\n")
if device.type == "cuda":
    torch.cuda.reset_peak_memory_stats(device)
for ep in range(start_ep, epochs if stop_reason is None else start_ep):
    _lr_epoch_start = scheduler.get_last_lr()[0]
    model.train()
    t1 = default_timer()

    train_l2 = train_vort_l2 = train_pres_l2 = 0

    for xx, yy, mask in tqdm(train_loader, disable=not args.verbose):
        loss = 0
        xx = xx.to(device)
        yy = yy.to(device)
        mask = mask.to(device)
        yy = yy * mask

        if args.strategy == "recurrent":
            for t in range(yy.shape[-2]):
                y = yy[..., t, :]
                mas = mask[..., t, :]
                im = model(xx)
                im = im * mas
                loss += lploss(im.reshape(len(im), -1, num_channels_y), y.reshape(len(y), -1, num_channels_y))
                xx = torch.cat((xx[..., 1:, :], im), dim=-2)
            loss /= yy.shape[-2]
        else:
            im = model(xx)
            if args.strategy == "oneshot":
                im = im.squeeze(-1)
            loss, im = masked_relative_loss(lploss, im, yy, mask, num_channels_y,
                                            channel_weights=channel_weights)

        train_l2 += loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if not args.step and (args.lr_schedule_end == "continue" or scheduler.last_epoch < num_training_steps):
            scheduler.step()  # hold / stop: no step past T_max, the lr keeps its final value
        writer.add_scalar("Train/LR", scheduler.get_last_lr()[0], step_ct)
        step_ct += 1
    if args.step:
        scheduler.step()

    train_times.append(default_timer() - t1)

    # validation
    valid_l2 = valid_vort_l2 = valid_pres_l2 = 0
    valid_l2_by_channel = torch.zeros(num_channels_y, dtype=torch.float64)
    _n_scored = 0
    if scorer is not None:
        scorer.reset()
    with torch.no_grad():
        model.eval()
        model(xx)
        for xx, yy, mask in valid_loader:

            xx = xx.to(device)
            yy = yy.to(device)
            mask = mask.to(device)
            yy = yy * mask

            pred = get_eval_pred(model=model, x=xx, strategy=args.strategy, T=T, times=eval_times).view(len(xx), Sy, Sx, T, num_channels_y)
            valid_loss, pred, valid_ch = masked_relative_loss(lploss, pred, yy, mask, num_channels_y,
                                             channel_weights=channel_weights, return_channels=True)
            valid_l2 += valid_loss.item()
            valid_l2_by_channel += valid_ch.double().cpu()
            if scorer is not None:
                # H in m as export_predictions_dno.py writes it: prediction * validity mask (0 on inactive
                # cells with --loss_mask active), (T, y, x) float32; obs = PT H at T1..T24
                _h = pred[..., 0].permute(0, 3, 1, 2).float().cpu().numpy()
                _o = yy[..., 0].permute(0, 3, 1, 2).float().cpu().numpy()
                for _b in range(_h.shape[0]):
                    _eid = valid_ids[_n_scored]
                    if _n_scored == 0 and not np.array_equal(mask[_b, :, :, 0, 0].cpu().numpy(), scorer.mask):
                        raise RuntimeError("the loader's validity mask differs from threshold_sensitivity.active_mask")
                    scorer.add(_eid, _h[_b], _o[_b])
                    _n_scored += 1

    t2 = default_timer()
    if args.verbose:
        print(f"Ep: {ep}, time: {t2 - t1}, train: {train_l2 / ntrain}, valid: {valid_l2 / nvalid}")

    writer.add_scalar("Train/Loss", train_l2 / ntrain, ep)
    writer.add_scalar("Valid/Loss", valid_l2 / nvalid, ep)
    valid_by_channel = (valid_l2_by_channel / nvalid).tolist()
    for _name, _v in zip(CHANNEL_NAMES, valid_by_channel):
        writer.add_scalar(f"Valid/Loss_{_name}", _v, ep)
    with open(path_valid_channels, "a") as _fc:
        _fc.write(f"{ep},{train_l2 / ntrain!r},{valid_l2 / nvalid!r},"
                  + ",".join(repr(v) for v in valid_by_channel) + "\n")

    _vs = None
    if rule is not None:
        _vs = scorer.summary()
        if len(_vs["per_event_rmse_A"]) != nvalid:
            raise RuntimeError(f"scored {len(_vs['per_event_rmse_A'])} valid events, expected {nvalid}")
        # finite schedule (hold / stop): patience counts only once the lr schedule has ended
        _count = args.lr_schedule_end == "continue" or (args.lr_schedule_end == "hold" and ep + 1 > lr_schedule_epochs)
        _improved = rule.update(_vs["rmse_A"], ep + 1, count=_count)  # rule epochs are 1-based
        _valid_hist[ep] = {k: v for k, v in _vs.items() if k != "per_event_rmse_A"}
        print(f"  valid RMSE_A {_vs['rmse_A']:.6f} (CSI0.05 {_vs['csi_0.05']:.4f}) | best epoch {rule.best_epoch - 1} "
              f"{rule.best:.6f} | since improvement {rule.since}/{args.early_stopping}", flush=True)
    else:
        _improved = valid_l2 < best_valid
    if _improved:
        best_epoch = ep
        best_valid = valid_l2
        best_valid_by_channel = dict(zip(CHANNEL_NAMES, valid_by_channel))
        # torch.save(model.state_dict(), path_model)
        state_dict = model.state_dict()
        torch.save({'epoch': best_epoch, 'state_dict': state_dict,
                    'rain_input_scale': args.rain_input_scale,
                    # domain handling (absent in older checkpoints = original defaults)
                    'dem_norm': args.dem_norm, 'mask_channel': bool(args.mask_channel),
                    'loss_mask': args.loss_mask, 'dem_constants': dem_constants,
                    'num_input_channels': num_channels,
                    'lr_schedule_epochs': (args.lr_schedule_epochs if args.lr_schedule_epochs is not None
                                           else epochs) if not args.step else None,
                    'best_valid_loss': best_valid / nvalid,
                    'channel_weights': list(channel_weights),
                    'best_valid_loss_by_channel': best_valid_by_channel,
                    # architecture (absent in older checkpoints = width 10, no local branch)
                    'dno_width': args.dno_width, 'local_branch': args.local_branch,
                    'local_zero_init': bool(args.local_zero_init),
                    'model_variant': model_variant, 'parameter_counts': param_counts,
                    'args': vars(args),
                    # robustness study (absent in older checkpoints = valid_loss selection)
                    'select_metric': args.select_metric,
                    'valid_rmse_a': None if _vs is None else _vs['rmse_A'],
                    'valid_scores': None if _vs is None else _valid_hist[ep]}, path_model)
    if args.lr_schedule_end == "stop" and ep + 1 == lr_schedule_epochs:
        stop_reason = "schedule_end"
    if rule is not None:
        with open(path_valid_scores, "a") as _fc:
            _row = [ep, train_l2 / ntrain, valid_l2 / nvalid, _vs["rmse_A"], _vs["rmse_A_pooled"], _vs["csi_0.05"],
                    _vs["csi_0.3"], _vs["pod_0.05"], _vs["far_0.05"], _lr_epoch_start, rule.best_epoch - 1,
                    rule.best, rule.since, default_timer() - t1,
                    torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else ""]
            _fc.write(",".join(repr(v) if isinstance(v, float) else str(v) for v in _row) + "\n")
        if stop_reason is None and rule.should_stop():
            stop_reason = "patience"
        elif stop_reason is None and ep == epochs - 1:
            stop_reason = "cap"
    elif args.early_stopping and stop_reason is None:
        if ep - best_epoch > args.early_stopping:
            stop_reason = "patience"
    if stop_reason is None and ep == epochs - 1:
        stop_reason = "cap"
    if args.run_dir:
        torch.save({'epoch': ep, 'state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(), 'rng_state': RU.rng_state(),
                    'args': vars(args), 'step_ct': step_ct, 'train_times': train_times,
                    'best_valid': best_valid, 'best_epoch': best_epoch, 'best_valid_by_channel': best_valid_by_channel,
                    'train_l2': train_l2, 'valid_l2': valid_l2, 'valid_by_channel': valid_by_channel,
                    'patience_rule': None if rule is None else rule.state_dict(), 'valid_history': _valid_hist,
                    'stop_reason': stop_reason,
                    'segments': _segments + [{"wall_seconds": time.time() - _t_script0, "commit": RU.git_commit(),
                                              "gpu_peak_mb": (torch.cuda.max_memory_allocated(device) / 2**20
                                                              if device.type == "cuda" else None),
                                              "host": os.uname().nodename, "last_epoch": ep}]},
                   _resume_path.with_suffix(".pt.tmp"))
        os.replace(_resume_path.with_suffix(".pt.tmp"), _resume_path)
    if stop_reason is not None:
        break
    if args.interrupt_after_epoch and ep + 1 >= args.interrupt_after_epoch:
        print(f"--interrupt_after_epoch {args.interrupt_after_epoch}: leaving as a time-out would", flush=True)
        raise SystemExit(0)

stop = default_timer()
train_time = stop - start
train_times = torch.tensor(train_times).mean().item()
num_eval = len(eval_times)
eval_times = torch.tensor(eval_times).mean().item()
model.eval()
# test
checkpoint = torch.load(path_model)
state_dict = checkpoint['state_dict']
model.load_state_dict(state_dict)
model.eval()
test_l2 = test_vort_l2 = test_pres_l2 = test_nse = test_corr = test_csi_1 = test_csi_2 = test_csi_3 = 0
rotations_l2 = 0
reflections_l2 = 0
test_rt_l2 = 0
test_rf_l2 = 0
test_loss_by_channel = None
key = 0
i = 0
total_time = 0
sample_count = 0

with torch.no_grad():
    for xx, yy, mask in (test_loader if not args.skip_test_eval else []):
        xx = xx.to(device)
        yy = yy.to(device)
        mask = mask.to(device)
        yy = yy * mask
        input_data = xx
        # print('xx', xx.shape)
        # print('yy', yy.shape)
        # Start
        start_time = time.time()
        pred = get_eval_pred(model=model, x=xx, strategy=args.strategy, T=T, times=[]).view(len(xx), Sy, Sx, T, num_channels_y)
        # End
        end_time = time.time()
        batch_time = end_time - start_time
        total_time += batch_time
        sample_count += len(xx)
        # print(f"Average prediction time per sample: {batch_time:.4f} seconds, lens of samples: {len(xx)}")

        pred = pred * mask
        # print('pred', pred.shape)
        test_l2 += lploss(pred.reshape(len(pred), -1, num_channels_y), yy.reshape(len(yy), -1, num_channels_y)).item()
        test_nse += nse(pred.reshape(len(pred), -1, num_channels_y), yy.reshape(len(yy), -1, num_channels_y)).item()
        test_corr += corr(pred.reshape(len(pred), -1, num_channels_y), yy.reshape(len(yy), -1, num_channels_y)).item()
        test_csi_1 += critical_success_index(pred[..., 0:1].reshape(len(pred), -1, 1),
                                             yy[..., 0:1].reshape(len(yy), -1, 1), 0.01).item()
        test_csi_2 += critical_success_index(pred[..., 0:1].reshape(len(pred), -1, 1),
                                             yy[..., 0:1].reshape(len(yy), -1, 1), 0.1).item()
        test_csi_3 += critical_success_index(pred[..., 0:1].reshape(len(pred), -1, 1),
                                             yy[..., 0:1].reshape(len(yy), -1, 1), 0.5).item()

if args.skip_test_eval:
    ntest = float("nan")  # no test metric is computed; every Test_* field below is nan
print('sample_count', sample_count)
print('ntest', ntest)
average_time_per_sample = total_time / sample_count if sample_count > 0 else 0
test_time_l2 = test_space_l2 = ntest_super = test_int_space_l2 = test_int_time_l2 = None

print(f"Average prediction time per sample: {average_time_per_sample:.4f} seconds")
print(f"{args.model_type} done training; \nTest: {test_l2 / ntest}, Test_nse: {test_nse / ntest}, Test_corr: {test_corr / ntest}, Test_csi_1: {test_csi_1 / ntest}, Test_csi_2: {test_csi_2 / ntest}, Test_csi_3: {test_csi_3 / ntest}")
summary = f"Args: {str(args)}" \
          f"\nParameters: {complex_ct}" \
          f"\nTrain time: {train_time}" \
          f"\nMean epoch time: {train_times}" \
          f"\nMean inference time: {eval_times}" \
          f"\nNum inferences: {num_eval}" \
          f"\nTrain: {train_l2 / ntrain}" \
          f"\nValid: {valid_l2 / nvalid}" \
          f"\nTest: {test_l2 / ntest}" \
          f"\nTest_nse: {test_nse/ntest}" \
          f"\nTest_corr: {test_corr/ntest}" \
          f"\nTest_csi_1: {test_csi_1/ntest}" \
          f"\nTest_csi_2: {test_csi_2/ntest}" \
          f"\nTest_csi_3: {test_csi_3/ntest}" \
          f"\nSuper Space Test: {test_space_l2}" \
          f"\nSuper Space Interpolation Test: {test_int_space_l2}" \
          f"\nSuper S: {S_super}" \
          f"\nSuper Time Test: {test_time_l2}" \
          f"\nSuper Time Interpolation Test: {test_int_time_l2}" \
          f"\nSuper T: {T_super}" \
          f"\nBest Valid: {best_valid / nvalid}" \
          f"\nChannel weights (H, Vx, Vy): {list(channel_weights)}" \
          f"\nValid by channel, last epoch (H, Vx, Vy): {valid_by_channel}" \
          f"\nBest Valid by channel (H, Vx, Vy): {best_valid_by_channel}" \
          f"\nModel variant: {model_variant} (dno_width {args.dno_width}, local_branch {args.local_branch}, " \
          f"local_zero_init {args.local_zero_init})" \
          f"\nParameters: {param_counts['tensor_elements']} tensor elements, " \
          f"{param_counts['real_parameters']} real parameters (complex counted twice)" \
          f"\nEpochs trained: {ep}"
txt = "results"
if args.txt_suffix:
    txt += f"_{args.txt_suffix}"
txt += ".txt"

with open(os.path.join(root, txt), 'w') as f:
    f.write(summary)
writer.flush()

if args.run_dir:
    _last = torch.load(_resume_path, map_location="cpu")
    _segs = _last["segments"][:-1] + [{**_last["segments"][-1], "wall_seconds": time.time() - _t_script0}]
    _wall = sum(s["wall_seconds"] for s in _segs)
    _peaks = [s["gpu_peak_mb"] for s in _segs if s.get("gpu_peak_mb") is not None]
    _best_scores = _valid_hist.get(best_epoch) if rule is not None else None
    RU.write_final_json(os.path.join(root, "final.json"), {
        "model": "DNO", "model_variant": model_variant, "run_dir": root,
        "select_metric": args.select_metric,
        "best_epoch": best_epoch + 1, "best_epoch_index0": best_epoch,
        "best_valid_rmse_a": None if _best_scores is None else _best_scores["rmse_A"],
        "best_valid_scores": _best_scores,
        "best_valid_loss": best_valid / nvalid,
        "stop_reason": _last["stop_reason"], "epochs_run": _last["epoch"] + 1, "max_epochs": epochs,
        "patience": args.early_stopping, "min_delta_rel": args.min_delta_rel,
        "lr_schedule_epochs": (args.lr_schedule_epochs if args.lr_schedule_epochs is not None else epochs)
        if not args.step else None,
        "lr_schedule_end": args.lr_schedule_end,
        "wall_seconds": _wall, "gpu_hours": _wall / 3600.0 if device.type == "cuda" else 0.0,
        "peak_gpu_mem_mb": max(_peaks) if _peaks else None, "segments": _segs,
        "git_commit": RU.git_commit(), "git_commits": sorted({s["commit"] for s in _segs if s["commit"]}),
        "parameter_counts": param_counts, "valid_event_ids": valid_ids, "test_split_loaded": not args.skip_test_eval,
        "flags": vars(args),
    })
    print(f"final.json written: stop {_last['stop_reason']}, best epoch {best_epoch} (0-based), "
          f"wall {_wall / 3600:.2f} h", flush=True)

writer.close()





