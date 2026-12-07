import re
import torch
import os
import numpy as np

################################################################
# Dataset class
################################################################
def _natural_sort_key(name):
    parts = re.split(r"(\d+)", name)
    return tuple(
        (0, int(part)) if part.isdigit()
        else (1, part.casefold())
        for part in parts
    )


def _validate_oneshot_tensor(
    tensor,
    tensor_path,
    required_timesteps,
    required_channels=5,
):
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(
            f"Expected a torch.Tensor in {tensor_path}, "
            f"but found {type(tensor).__name__}"
        )

    if tensor.ndim != 4:
        raise ValueError(
            f"Expected oneshot tensor shape [X, Y, T, C] in "
            f"{tensor_path}, but found shape {tuple(tensor.shape)}"
        )

    if tensor.shape[-2] < required_timesteps:
        raise ValueError(
            f"Tensor in {tensor_path} has only "
            f"{tensor.shape[-2]} timesteps; "
            f"at least {required_timesteps} are required"
        )

    if tensor.shape[-1] < required_channels:
        raise ValueError(
            f"Tensor in {tensor_path} has only "
            f"{tensor.shape[-1]} channels; "
            f"at least {required_channels} are required"
        )


################################################################
# Optional domain handling (all off by default = original behaviour)
################################################################
DEM_NORMS = ("row_l2", "global_active")
LOSS_MASKS = ("none", "active")
# Defaults that reproduce the original preprocessing; a checkpoint without
# these keys was trained with them.
DOMAIN_DEFAULTS = {"dem_norm": "row_l2", "mask_channel": False, "loss_mask": "none", "dem_constants": None}


def active_mask_from_dem(dem2d):
    """Active cells A = dem < dem.max() (the raster maximum is the inactive fill value)."""
    return dem2d < dem2d.max()


def mask_sha256(mask):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(np.asarray(mask, dtype=np.uint8)).tobytes()).hexdigest()


def dem_global_constants(dem2d, expected_active=None):
    """One pair of min-max constants on the active cells of a (Y, X) DEM (raw elevation, m)."""
    dem2d = torch.as_tensor(dem2d)
    A = active_mask_from_dem(dem2d)
    n_active = int(A.sum())
    if expected_active is not None and n_active != int(expected_active):
        raise ValueError(f"{n_active} active cells (dem < dem.max()), expected {expected_active}")
    z = dem2d[A].double()
    return {"z_min_A": float(z.min()), "z_max_A": float(z.max()), "n_active": n_active,
            "mask_sha256": mask_sha256(A.numpy()), "shape": list(dem2d.shape)}


def dem_global_active(dem2d, constants):
    """Inactive cells take the elevation of the nearest active cell (scipy EDT indices), then
    z' = (z - z_min_A) / (z_max_A - z_min_A) with the stored constants. Returns (z' (Y, X) float32, A)."""
    from scipy import ndimage
    dem = np.asarray(dem2d, dtype=np.float64)
    A = dem < dem.max()
    if int(A.sum()) != constants["n_active"] or mask_sha256(A) != constants["mask_sha256"]:
        raise ValueError("active mask of this event differs from the stored reference mask")
    if float(dem[A].min()) != constants["z_min_A"] or float(dem[A].max()) != constants["z_max_A"]:
        raise ValueError("active-cell DEM range of this event differs from the stored constants")
    _, (iy, ix) = ndimage.distance_transform_edt(~A, return_indices=True)
    filled = dem[iy, ix]
    zn = (filled - constants["z_min_A"]) / (constants["z_max_A"] - constants["z_min_A"])
    return torch.from_numpy(zn.astype(np.float32)), torch.from_numpy(A)


def domain_config_from_checkpoint(checkpoint):
    """Domain-handling options stored in a checkpoint; missing keys mean the original defaults."""
    cfg = dict(DOMAIN_DEFAULTS)
    if isinstance(checkpoint, dict):
        for k in cfg:
            if checkpoint.get(k) is not None:
                cfg[k] = checkpoint[k]
    cfg["mask_channel"] = bool(cfg["mask_channel"])
    assert cfg["dem_norm"] in DEM_NORMS and cfg["loss_mask"] in LOSS_MASKS, cfg
    if cfg["dem_norm"] == "global_active" and not cfg["dem_constants"]:
        raise ValueError("checkpoint uses dem_norm=global_active but stores no dem_constants")
    return cfg


def num_input_channels(mask_channel):
    """Model input channels: H, Vx, Vy, rainfall, DEM (+ active mask)."""
    return 5 + int(bool(mask_channel))


DEFAULT_CHANNEL_WEIGHTS = (1.0, 1.0, 1.0)  # H, Vx, Vy: plain mean of the three relative losses (original)
CHANNEL_NAMES = ("H", "Vx", "Vy")


def parse_channel_weights(text, n_out=3):
    """'1,0.25,0.25' -> (1.0, 0.25, 0.25); non-negative, finite, positive sum, one weight per channel."""
    w = tuple(float(v) for v in str(text).split(","))
    if len(w) != n_out or not all(np.isfinite(v) and v >= 0 for v in w) or sum(w) <= 0:
        raise ValueError(f"channel_weights {text!r}: need {n_out} finite non-negative values with a positive sum")
    return w


def channel_weights_from_checkpoint(checkpoint):
    """Channel weights stored in a checkpoint; absent (older checkpoints) = DEFAULT_CHANNEL_WEIGHTS."""
    w = checkpoint.get("channel_weights") if isinstance(checkpoint, dict) else None
    return DEFAULT_CHANNEL_WEIGHTS if w is None else tuple(float(v) for v in w)


# DNO architecture options (absent in older checkpoints = the original DNO: width 10, no local branch).
DNO_ARCH_DEFAULTS = {"dno_width": 10, "local_branch": "none", "local_zero_init": False}


def dno_arch_from_checkpoint(checkpoint):
    """{'dno_width', 'local_branch', 'local_zero_init'} stored in a checkpoint; missing keys = the original DNO.
    local_zero_init only affects the initialisation, not a loaded model."""
    arch = dict(DNO_ARCH_DEFAULTS)
    if isinstance(checkpoint, dict):
        for k in arch:
            if checkpoint.get(k) is not None:
                arch[k] = checkpoint[k]
    arch["dno_width"] = int(arch["dno_width"])
    arch["local_zero_init"] = bool(arch["local_zero_init"])
    return arch


def dno_variant_name(local_branch):
    """'DNO' for the published architecture, 'DNO-local' with the full-resolution 3x3 local branch."""
    return "DNO" if local_branch in (None, "none") else "DNO-local"


def parameter_counts(model):
    """Both conventions: tensor elements (a complex weight counts once) and real parameters (twice)."""
    params = list(model.parameters())
    return {"tensor_elements": int(sum(p.numel() for p in params)),
            "real_parameters": int(sum(p.numel() * (2 if p.is_complex() else 1) for p in params))}


def uniform_channel_weights(weights):
    return weights is None or all(float(v) == float(weights[0]) for v in weights)


def relative_loss_per_channel(lploss, pred_flat, target_flat):
    """(batch, channels) relative Lp error ||e_c|| / ||y_c|| of (batch, cells, channels) tensors, the same
    expression as LpLoss.rel before its mean over channels."""
    return torch.norm(pred_flat - target_flat, lploss.p, 1) / torch.norm(target_flat, lploss.p, 1)


def weighted_relative_loss(lploss, pred_flat, target_flat, channel_weights=None):
    """Relative Lp loss with per-channel weights: sum_c w_c L_c / sum_c w_c per sample, then summed (or
    averaged, per lploss.size_average) over the batch. Uniform weights (default) call lploss itself, so the
    value is exactly the original loss."""
    if uniform_channel_weights(channel_weights):
        return lploss(pred_flat, target_flat)
    r = relative_loss_per_channel(lploss, pred_flat, target_flat)
    w = torch.as_tensor(channel_weights, dtype=r.dtype, device=r.device)
    per_sample = (r * w).sum(-1) / w.sum()
    return per_sample.mean() if lploss.size_average else per_sample.sum()


def masked_relative_loss(lploss, pred, target, mask, n_out, channel_weights=None, return_channels=False):
    """DNO_main's loss: prediction and target multiplied by the validity mask, then the relative Lp
    per channel. With loss_mask=active the mask is zero on inactive cells, so numerator and
    denominator only see active cells and the prediction is exactly 0 there. The channels are
    combined with weighted_relative_loss (default weights: plain mean, the original loss).
    Returns (loss, masked prediction), plus the (channels,) per-channel relative losses summed over the
    batch (detached) if return_channels."""
    pred = pred * mask
    p = pred.reshape(len(pred), -1, n_out)
    t = (target * mask).reshape(len(target), -1, n_out)
    loss = weighted_relative_loss(lploss, p, t, channel_weights)
    if return_channels:
        return loss, pred, relative_loss_per_channel(lploss, p, t).detach().sum(0)
    return loss, pred


class flood_data(torch.utils.data.Dataset):
    def __init__(self, path_root, T_in, T_out=None, train=True, strategy="markov", std=0.0,
                 rain_input_scale=1.0, dem_norm="row_l2", mask_channel=False, loss_mask="none",
                 dem_constants=None):
        if dem_norm not in DEM_NORMS or loss_mask not in LOSS_MASKS:
            raise ValueError(f"dem_norm {dem_norm!r} / loss_mask {loss_mask!r} not in {DEM_NORMS} / {LOSS_MASKS}")
        self.dem_norm = dem_norm
        self.mask_channel = bool(mask_channel)
        self.loss_mask = loss_mask
        self.dem_constants = dem_constants
        self.domain_options = dem_norm != "row_l2" or self.mask_channel or loss_mask != "none"
        if self.domain_options and strategy != "oneshot":
            raise NotImplementedError("dem_norm/mask_channel/loss_mask are implemented for strategy=oneshot only")
        if dem_norm == "global_active" and not dem_constants:
            raise ValueError("dem_norm=global_active needs dem_constants (see dem_global_constants)")
        self.markov = strategy == "markov"
        self.teacher_forcing = strategy == "teacher_forcing"
        self.one_shot = strategy == "oneshot"
        self.path_root = path_root
        # self.data = data[..., :(T_in + T_out)] if self.one_shot else data[..., :(T_in + T_out), :]
        pt_files = [
            name
            for name in os.listdir(self.path_root)
            if name.lower().endswith(".pt")
            and os.path.isfile(os.path.join(self.path_root, name))
        ]

        pt_files.sort(
            key=lambda name: (_natural_sort_key(name), name.casefold(), name)
        )

        if not pt_files:
            raise FileNotFoundError(
                f"No .pt files found in dataset directory: {self.path_root}"
            )

        self.data = [
            os.path.join(self.path_root, name)
            for name in pt_files
        ]

        print("number", len(self.data))
        self.nt = T_in + T_out
        self.T_in = T_in
        self.T_out = T_out
        self.num_hist = 1 if self.markov else self.T_in
        self.train = train
        self.noise_std = std
        # Multiplier applied to raw rainfall before log(1 + p/eps)/10.
        # 1.0 reproduces the original behaviour. Stockbridge tensors store m/s,
        # for which the original transform yields inputs of ~1e-5..1e-3 (rainfall
        # effectively invisible); 3.6e6 converts m/s -> mm/h first.
        self.rain_input_scale = float(rain_input_scale)

    def log_transform(self, data, eps=1e-2):
        return torch.log(1 + data/eps)

    def rain_transform(self, rain):
        return self.log_transform(rain * self.rain_input_scale) / 10.0

    def __len__(self):
        if self.train:
            if self.markov:
                return len(self.data) * (self.nt - 1)
            if self.teacher_forcing:
                return len(self.data) * (self.nt - self.T_in)
        return len(self.data)

    def __getitem__(self, idx):
        if not self.train or not (self.markov or self.teacher_forcing): # full target: return all future steps
            pde_path = self.data[idx]
            # path_idx = os.path.join(path_root, str(idx) + ".pt")
            pde = torch.load(pde_path, map_location="cpu")
            if self.one_shot:
                _validate_oneshot_tensor(
                    pde,
                    pde_path,
                    required_timesteps=self.nt,
                    required_channels=5,
                )
            # pde = pde.permute(1, 2, 0, 3)
            if self.one_shot:
                x = pde[..., :self.T_in, :3]
                mask = (x[..., 0:1] == 0.0)
                x[..., 1:2][mask] = 0.0
                x[..., 2:3][mask] = 0.0
                x[..., :3] = torch.nan_to_num(x[..., :3], nan=0.0)
                x1 = x.unsqueeze(-3).repeat([1, 1, self.T_out, 1, 1])
                # x_n = x.numpy()
                # x_n = np.nan_to_num(x_n, nan=-99999)
                # x_n = np.ma.masked_array(x_n, mask=(x_n < -2000))
                # x = torch.from_numpy(x_n).float()
                # nan_mask = torch.isnan(x)
                # contains_nan = torch.any(nan_mask)
                # print('contains_nan', contains_nan)
                p = pde[..., self.T_in:(self.T_in + self.T_out), 3:4]
                x2 = self.rain_transform(p)
                x2 = torch.unsqueeze(x2, dim = -1)
                if self.dem_norm == "row_l2":
                    z = pde[..., self.T_in:(self.T_in + self.T_out), 4:5]
                    max_z = z.max()
                    z_value = max_z + 30.0
                    z = torch.nan_to_num(z, nan=z_value)
                    x3 = torch.nn.functional.normalize(z)
                    x3 = torch.unsqueeze(x3, dim=-1)
                active = None
                if self.domain_options:
                    dem_t = pde[..., :, 4]
                    if not bool(torch.all(dem_t == dem_t[..., :1])):
                        raise ValueError(f"DEM varies in time in {pde_path}")
                    if self.dem_norm == "global_active":
                        zn, active = dem_global_active(dem_t[..., 0].numpy(), self.dem_constants)
                        x3 = zn[:, :, None, None, None].expand(-1, -1, self.T_out, 1, 1).clone()
                    else:
                        active = active_mask_from_dem(dem_t[..., 0])
                x = torch.cat((x1, x2), dim=-1)
                x = torch.cat((x, x3), dim=-1)
                if self.mask_channel:
                    a_ch = active.to(x.dtype)[:, :, None, None, None].expand(-1, -1, self.T_out, 1, 1)
                    x = torch.cat((x, a_ch), dim=-1)
                # x = x.unsqueeze(-3).repeat([1, 1, self.T_out, 1, 1])
                y = pde[..., self.T_in:(self.T_in + self.T_out), :3]
                mask_y = (y[..., 0:1] == 0.0)
                y[..., 1:2][mask_y] = 0.0
                y[..., 2:3][mask_y] = 0.0
                mask_tensor = ~torch.isnan(y)
                if self.loss_mask == "active":
                    mask_tensor = mask_tensor & active[:, :, None, None]
                y = torch.nan_to_num(y, nan=0.0)
            else:
                x = pde[..., (self.T_in - self.num_hist):self.T_in, :3]
                mask = (x[..., 0:1] == 0.0)
                x[..., 1:2][mask] = 0.0
                x[..., 2:3][mask] = 0.0
                x[..., :3] = torch.nan_to_num(x[..., :3], nan=0.0)
                x1 = x.unsqueeze(-3).repeat([1, 1, self.T_out, 1, 1])
                # x_n = x.numpy()
                # x_n = np.nan_to_num(x_n, nan=-99999)
                # x_n = np.ma.masked_array(x_n, mask=(x_n < -2000))
                # x = torch.from_numpy(x_n).float()
                # nan_mask = torch.isnan(x)
                # contains_nan = torch.any(nan_mask)
                # print('contains_nan', contains_nan)
                p = pde[..., self.T_in:(self.T_in + self.T_out), 3:4]
                x2 = self.rain_transform(p)
                z = pde[..., self.T_in:(self.T_in + self.T_out), 4:5]
                max_z = z.max()
                z_value = max_z + 30.0
                z = torch.nan_to_num(z, nan=z_value)
                x3 = torch.nn.functional.normalize(z)
                x = torch.cat((x1, x2), dim=-1)
                x = torch.cat((x, x3), dim=-1)
                # x[..., :4] = self.log_transform(x[..., :4])
                y = pde[..., self.T_in:(self.T_in + self.T_out), :3]
                mask_y = (y[..., 0:1] == 0.0)
                y[..., 1:2][mask_y] = 0.0
                y[..., 2:3][mask_y] = 0.0
                mask_tensor = ~torch.isnan(y)
                y = torch.nan_to_num(y, nan=0.0)
            return x, y, mask_tensor
        pde_idx = idx // (self.nt - self.num_hist) # Markov / teacher forcing: only return one future step
        t_idx = idx % (self.nt - self.num_hist) + self.num_hist
        pde_path = self.data[pde_idx]
        # path_idx = os.path.join(path_root, str(pde_idx) + ".pt")
        # pde = torch.load(path_idx)
        pde = torch.load(pde_path, map_location="cpu")
        pde = pde.permute(1, 2, 0, 3)
        x = pde[..., (t_idx - self.num_hist):t_idx, :]
        mask = (x[..., 0:1] == 0.0)
        x[..., 1:2][mask] = 0.0
        x[..., 2:3][mask] = 0.0
        # mask_tensor = torch.isnan(x[..., :3])
        x[..., :3] = torch.nan_to_num(x[..., :3], nan=0.0)
        max_z = x[..., -1].max()
        z_value = max_z + 30.0
        x[..., -1] = torch.nan_to_num(x[..., -1], nan=z_value)
        x[..., -1] = torch.nn.functional.normalize(x[..., -1])
        x[..., 3:4] = self.rain_transform(x[..., 3:4])
        # x[..., :4] = self.log_transform(x[..., :4])
        y = pde[..., t_idx, :3]
        mask_y = (y[..., 0:1] == 0.0)
        y[..., 1:2][mask_y] = 0.0
        y[..., 2:3][mask_y] = 0.0
        mask_tensor = ~torch.isnan(y)
        y = torch.nan_to_num(y, nan=0.0)
        if self.noise_std > 0:
            x += torch.randn(*x.shape, device=x.device) * self.noise_std

        return x, y, mask_tensor

################################################################
# Lploss: code from https://github.com/zongyi-li/fourier_neural_operator
################################################################
#loss function with rel/abs Lp loss
class LpLoss(object):
    def __init__(self, d=2, p=2, size_average=True, reduction=True):
        super(LpLoss, self).__init__()

        # Dimension and Lp-norm type are postive
        assert d > 0 and p > 0

        self.d = d
        self.p = p
        self.reduction = reduction
        self.size_average = size_average

    def abs(self, x, y):
        num_examples = x.size()[0]

        # Assume uniform mesh
        h = 1.0 / (x.size()[1] - 1.0)

        all_norms = (h**(self.d/self.p))*torch.norm(x.view(num_examples,-1) - y.view(num_examples,-1), self.p, 1)

        if self.reduction:
            if self.size_average:
                return torch.mean(all_norms)
            else:
                return torch.sum(all_norms)

        return all_norms

    def rel(self, x, y):
        num_examples = x.size()[0]
        assert x.shape == y.shape and len(x.shape) == 3, "wrong shape"
        # diff_norms = torch.norm(x.reshape(num_examples, -1) - y.reshape(num_examples, -1) + 1e-3, self.p, 1)
        # y_norms = torch.norm(y.reshape(num_examples, -1) + 1e-3, self.p, 1)
        diff_norms = torch.norm(x - y, self.p, 1)
        y_norms = torch.norm(y, self.p, 1)

        if self.reduction:
            loss = (diff_norms/(y_norms)).mean(-1) # average over channel dimension
            if self.size_average:
                return torch.mean(loss)
            else:
                return torch.sum(loss)

        return diff_norms/y_norms

    def __call__(self, x, y):
        return self.rel(x, y)


def nse(y_pred, y_true):
    numerator = torch.sum((y_true - y_pred) ** 2)
    denominator = torch.sum((y_true - torch.mean(y_true)) ** 2)
    nse = 1.0 - numerator / denominator
    return nse

def corr(y_pred, y_true):
    mean_true = torch.mean(y_true)
    mean_pred = torch.mean(y_pred)
    cov = torch.mean((y_true - mean_true) * (y_pred - mean_pred))
    std_true = torch.std(y_true)
    std_pred = torch.std(y_pred)
    cor  = cov / (std_true * std_pred)
    return cor

def critical_success_index(y_pred, y_true, threshold):
    hits = torch.sum(torch.logical_and(y_true > threshold, y_pred > threshold))
    misses = torch.sum(torch.logical_and(y_true > threshold, y_pred <= threshold))
    false_alarms = torch.sum(torch.logical_and(y_true <= threshold, y_pred > threshold))
    csi = hits / (hits + misses + false_alarms + 1e-8)
    return csi

################################################################
# equivariance checks
################################################################
# function for checking equivariance to 90 rotations of a scalar field
def eq_check_rt(model, x, spatial_dims):
    model.eval()
    diffs = []
    with torch.no_grad():
        out = model(x)
        out[out == 0] = float("nan")
        for j in range(len(spatial_dims)):
            for l in range(j + 1, len(spatial_dims)):
                dims = [spatial_dims[j], spatial_dims[l]]
                diffs.append([((out.rot90(k=k, dims=dims) - model(x.rot90(k=k, dims=dims))) / out.rot90(k=k, dims=dims)).abs().nanmean().item() * 100 for k in range(1, 4)])
    return torch.tensor(diffs).mean().item()

# function for checking equivariance to reflections of a scalar field
def eq_check_rf(model, x, spatial_dims):
    model.eval()
    diffs = []
    with torch.no_grad():
        out = model(x)
        out[out == 0] = float("nan")
        for j in spatial_dims:
            diffs.append(((out.flip(dims=(j, )) - model(x.flip(dims=(j, )))) / out.flip(dims=(j, ))).abs().nanmean().item() * 100)
    return torch.tensor(diffs).mean().item()

################################################################
# grids
################################################################
class grid(torch.nn.Module):
    def __init__(self, twoD, grid_type):
        super(grid, self).__init__()
        assert grid_type in ["cartesian", "symmetric", "None"], "Invalid grid type"
        self.symmetric = grid_type == "symmetric"
        self.include_grid = grid_type != "None"
        self.grid_dim = (1 + (not self.symmetric) + (not twoD)) * self.include_grid
        if self.include_grid:
            if twoD:
                self.get_grid = self.twoD_grid
            else:
                self.get_grid = self.threeD_grid
        else:
            self.get_grid = torch.nn.Identity()
    def forward(self, x):
        return self.get_grid(x)

    def twoD_grid(self, x):
        shape = x.shape
        batchsize, size_x, size_y = shape[0], shape[1], shape[2]
        gridx = torch.linspace(0, 1, size_x).reshape(1, size_x, 1, 1).repeat([batchsize, 1, size_y, 1])
        gridy = torch.linspace(0, 1, size_y).reshape(1, 1, size_y, 1).repeat([batchsize, size_x, 1, 1])
        if not self.symmetric:
            grid = torch.cat((gridx, gridy), dim=-1)
        else:
            midx = 0.5
            midy = (size_y - 1) / (2 * (size_x - 1))
            gridx = (gridx - midx) ** 2
            gridy = (gridy - midy) ** 2
            grid = gridx + gridy
        grid = grid.to(x.device)
        return torch.cat((x, grid), dim=-1)

    def threeD_grid(self, x):
        shape = x.shape
        batchsize, size_x, size_y, size_z = shape[0], shape[1], shape[2], shape[3]
        gridx = torch.linspace(0, 1, size_x).reshape(1, size_x, 1, 1, 1).repeat([batchsize, 1, size_y, size_z, 1])
        gridy = torch.linspace(0, 1, size_y).reshape(1, 1, size_y, 1, 1).repeat([batchsize, size_x, 1, size_z, 1])
        gridz = torch.linspace(0, 1, size_z).reshape(1, 1, 1, size_z, 1).repeat([batchsize, size_x, size_y, 1, 1])
        if not self.symmetric:
            grid = torch.cat((gridx, gridy, gridz), dim=-1)
        else:
            midx = 0.5
            midy = (size_y - 1) / (2 * (size_x - 1))
            gridx = (gridx - midx) ** 2
            gridy = (gridy - midy) ** 2
            grid = torch.cat((gridx + gridy, gridz), dim=-1)
        grid = grid.to(x.device)
        return torch.cat((x, grid), dim=-1)

################################################################
# fourier continuation for fft and ders on non-periodic data
################################################################
class fc(object):
    def __init__(self, fc_d=3, fc_C=25):
        super(fc, self).__init__()

        self.fc_d = fc_d
        self.fc_C = fc_C

        fc_data_pairs = ((3, 6), (3, 12), (3, 25), (5, 25))
        assert (fc_d, fc_C) in fc_data_pairs, ">> Error: precomputed FC matrices not found for the input degree!"
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if self.fc_d == 3 and self.fc_C == 25:
            fc_A = torch.tensor([[0.577350269189425, 1.41421356237007, 4.08248290457551],
                                 [0.577350268932529, 2.12132033966420, 10.2062071802068],
                                 [0.577350221019144, 2.82842639268168, 18.7794060152318],
                                 [0.577347652221430, 3.53549399024348, 29.8012851068571],
                                 [0.577291059875212, 4.24173355523443, 43.2551322460336],
                                 [0.576658953051786, 4.93909676130202, 58.9693320070330],
                                 [0.572570029004639, 5.58268162484116, 75.9760350811826],
                                 [0.555837186090934, 6.02703866329299, 91.0846940619291],
                                 [0.509831647972551, 6.00048596828142, 98.1277933706341],
                                 [0.421270599722172, 5.26159744521892, 91.0174238476298],
                                 [0.298559139312803, 3.88635368624552, 69.8896198069309],
                                 [0.174035832724397, 2.33081834487773, 43.0524050354295],
                                 [0.0806753357082983, 1.10206203421019, 20.7407332422353],
                                 [0.0288930418776341, 0.400289045332448, 7.63521737660355],
                                 [0.00777163554111367, 0.108783666634782, 2.09560532833085],
                                 [0.00152109005402703, 0.0214568816355638, 0.416455939791407],
                                 [0.000208380234960350, 0.00295706340634324, 0.0577289864413102],
                                 [1.89994028313830e-05, 0.000270889262028986, 0.00531296816181229],
                                 [1.07736236480021e-06, 1.54193275128022e-05, 0.000303559104610551],
                                 [3.45792118873408e-08, 4.96450646712166e-07, 9.80397286157291e-06],
                                 [5.48560209319221e-10, 7.89621720928448e-09, 1.56342203350098e-07],
                                 [3.50735040678574e-12, 5.05981661205677e-11, 1.00404742641513e-09],
                                 [6.52264500069445e-15, 9.42766487410956e-14, 1.87435770403075e-12],
                                 [1.99918217690639e-18, 2.89433588113721e-17, 5.76393682469331e-16],
                                 [3.27190167760519e-23, 4.74378753707539e-22, 9.46086295849135e-21]])
            fc_Q = torch.tensor([[0.577350269189626, -0.707106781186548, 0.408248290463863],
                                 [0.577350269189626, 0, -0.816496580927726],
                                 [0.577350269189626, 0.707106781186548, 0.408248290463863]])
        elif self.fc_d == 3 and self.fc_C == 6:
            fc_A = torch.tensor([[0.483868985307726, 0.964483282153122, 1.45399048686443],
                                 [0.327637155684739, 0.837213869787502, 1.88530013923995],
                                 [0.157342696770378, 0.457454312621708, 1.23309224217555],
                                 [0.0473720802649667, 0.148437703116213, 0.442738391766524],
                                 [0.00712731551515447, 0.0234174352696140, 0.0744836680937376],
                                 [0.000305680893875259, 0.00103738994246047, 0.00344990240574944]])
            fc_Q = torch.tensor([[0.577350269189626, -0.707106781186571, 0.408248290469261],
                                 [0.577350269189626, -2.35513868802566e-14, -0.816496580922371],
                                 [0.577350269189626, 0.707106781186524, 0.408248290469176]])
        elif self.fc_d == 3 and self.fc_C == 12:
            fc_A = torch.tensor([[0.573546998158633, 1.38271879584259, 3.56054049955439],
                                 [0.556560125288930, 1.94492807228321, 7.47317548872105],
                                 [0.510066046718126, 2.24265998438925, 10.1475854187773],
                                 [0.424298914594900, 2.16089107636261, 10.1986450056090],
                                 [0.308443695632726, 1.72956553670865, 7.85073632070237],
                                 [0.189194505600595, 1.13212135790947, 4.61894020810674],
                                 [0.0943851736050239, 0.591158561877336, 2.01548026040243],
                                 [0.0365633586637526, 0.236821168912075, 0.607959970913247],
                                 [0.0102748722786736, 0.0683057678956682, 0.107245988674933],
                                 [0.00187121305539315, 0.0127093245213994, 0.00528234785760654],
                                 [0.000178691074999025, 0.00123687092094845, -0.00113592686301733],
                                 [5.54545715050955e-06, 3.90864060407427e-05, -9.70937307549835e-05]])
            fc_Q = torch.tensor([[0.577350269189626, -0.707106781186571, 0.408248290469261],
                                 [0.577350269189626, -2.35513868802566e-14, -0.816496580922371],
                                 [0.577350269189626, 0.707106781186524, 0.408248290469176]])
        elif self.fc_d == 5 and self.fc_C == 25:
            fc_A = torch.tensor(
                [[0.447213595213893, 0.948683295425315, 1.87082866551978, 4.42718838564417, 15.0598750754598],
                 [0.447213566471397, 1.26491079655245, 3.74165453387796, 13.2815313368687, 65.2589232783266],
                 [0.447212450573684, 1.58112823059934, 6.14689495510080, 28.4591041307591, 179.978922289879],
                 [0.447191374730374, 1.89715982691718, 9.08465342229828, 51.5175937512142, 396.488186950784],
                 [0.446966918238617, 2.21128543843541, 12.5362266932715, 83.8049115386688, 756.975150786320],
                 [0.445479186233559, 2.51347442016254, 16.3914387996148, 125.512986200577, 1292.74214074293],
                 [0.438908561109676, 2.76710296179998, 20.2420970314981, 172.993074162615, 1978.10474822220],
                 [0.418619122985368, 2.88754975451463, 23.1220571972341, 215.119536388226, 2663.08991751941],
                 [0.373300556399696, 2.75856449291266, 23.6344830594980, 234.093637832804, 3070.54159967224],
                 [0.298335785994355, 2.31825947632122, 20.8522387775748, 215.990933668143, 2952.25128032015],
                 [0.205072820092728, 1.65156463965807, 15.3760499988086, 164.403004449191, 2313.95761273702],
                 [0.117049714956061, 0.966895368460470, 9.22502263196689, 100.901672765237, 1450.52467458190],
                 [0.0538541955574408, 0.453065603931456, 4.39999966589100, 48.9319254026378, 714.482617678240],
                 [0.0194453279835376, 0.165805429884090, 1.63157769459152, 18.3717245751179, 271.440908271919],
                 [0.00536208084274965, 0.0461885649130693, 0.459094234574135, 5.21916746800331, 77.8230392186869],
                 [0.00109492152815563, 0.00950637133551385, 0.0952341334581193, 1.09087064775007, 16.3851178230366],
                 [0.000159433272131088, 0.00139297290432927, 0.0140428463158209, 0.161840379168189, 2.44536200073336],
                 [1.57701275490821e-05, 0.000138492042265180, 0.00140339177869927, 0.0162554258102865,
                  0.246829722357186],
                 [9.93148306914283e-07, 8.75900860591491e-06, 8.91421685490032e-05, 0.00103691256056054,
                  0.0158107748841144],
                 [3.64187707221359e-08, 3.22354787675283e-07, 3.29273616098822e-06, 3.84404683743866e-05,
                  0.000588242397881924],
                 [6.84445515750482e-10, 6.07711557009970e-09, 6.22727773843944e-08, 7.29280794087538e-07,
                  1.11948617427213e-05],
                 [5.44798260931865e-12, 4.85034977964738e-11, 4.98403470395195e-10, 5.85298754658622e-09,
                  9.00944917393720e-08],
                 [1.35744246961945e-14, 1.21143860339078e-13, 1.24790124441774e-12, 1.46907623627354e-11,
                  2.26690195327967e-10],
                 [6.28970107833331e-18, 5.62526369280258e-17, 5.80740395643517e-16, 6.85182118735231e-15,
                  1.05963638253108e-13],
                 [1.96148342759244e-22, 1.75768510785428e-21, 1.81823606968664e-20, 2.14954096308993e-19,
                  3.33098142686937e-18]])
            fc_Q = torch.tensor(
                [[0.447213595499958, -0.632455532033676, 0.534522483824849, -0.316227766016838, 0.119522860933439],
                 [0.447213595499958, -0.316227766016838, -0.267261241912424, 0.632455532033676, -0.478091443733757],
                 [0.447213595499958, 0, -0.534522483824849, 0, 0.717137165600636],
                 [0.447213595499958, 0.316227766016838, -0.267261241912424, -0.632455532033676, -0.478091443733757],
                 [0.447213595499958, 0.632455532033676, 0.534522483824849, 0.316227766016838, 0.119522860933439]])

        fc_F1 = torch.flipud(torch.eye(self.fc_d))
        fc_F2 = torch.flipud(torch.eye(self.fc_C))

        self.fc_AQ = torch.matmul(fc_A, fc_Q.T).to(device)
        self.fc_AlQl = torch.matmul(torch.matmul(torch.matmul(fc_F2, fc_A), fc_Q.T), fc_F1).to(device)

    def fc_pad(self, x, domain_size=1.0):
        n_pts_x, n_pts_y, n_pts_z = x.shape[-3], x.shape[-2], x.shape[-1]
        # self.fc_A, self.fc_Q = self.fc_A.to(x.device), self.fc_Q.to(x.device)

        fc_h = domain_size / (n_pts_z - 1)
        fc_npoints_total = n_pts_z + self.fc_C
        fc_prd = fc_npoints_total * fc_h

        x = torch.cat((x, torch.matmul(self.fc_AlQl, x[..., :self.fc_d].unsqueeze(-1)).squeeze(-1)
                       + torch.matmul(self.fc_AQ, x[..., -self.fc_d:].unsqueeze(-1)).squeeze(-1)), dim=-1)

        return x, fc_prd

    def __call__(self, x, domain_size=1.0):
        return self.fc_pad(x, domain_size)


################################################################
# CEODLoss
################################################################
class CEODLoss:
    def __init__(self, bs, keep_dim=1, gamma=0.4, lamda=1, block_size=512, sample_size=1024):
        """
        Initialize the CEOD loss function.
        Args:
            keep_dim: Number of feature dimensions to keep (default: 1).
            gamma: Bandwidth parameter for the Gaussian kernel.
            lamda: Regularization coefficient.
            block_size: Block size for chunked computation.
            sample_size: Number of samples for random sampling.
        """
        self.bs = bs
        self.keep_dim = keep_dim
        self.gamma = gamma
        self.lamda = lamda
        self.block_size = block_size
        self.sample_size = sample_size

    def _reshape(self, x):
        """
        Flatten high-dimensional input into (total_samples, features) format.
        Args:
            x: Input tensor with shape [..., features].
        Returns:
            Flattened tensor with shape [total_samples, features].
        """
        if x.dim() > 2:
            # Flatten all dimensions except the last one (features)
            return x.reshape(x.shape[0], -1)
        return x

    def kernel(self, X, X2):
        """
        Compute the Gaussian kernel matrix (supports chunked computation).
        Args:
            X: Source domain input with shape [..., n_features].
            X2: Target domain input with shape [..., n_features].
        Returns:
            K: Kernel matrix with shape [N, M], where N and M are the number of samples.
        """
        # Reshape inputs to 2D tensors and cast to float32
        # X = self._reshape(X).float()  # [N, n_features], cast to float32
        # X2 = self._reshape(X2).float()  # [M, n_features], cast to float32

        # Transpose feature matrices
        X = X.t()  # [n_features, N]
        X2 = X2.t()  # [n_features, M]

        # Compute squared norms
        X_sq = torch.sum(X ** 2, dim=0)  # [N,]
        X2_sq = torch.sum(X2 ** 2, dim=0)  # [M,]

        # Compute distance matrix in chunks
        # print(X.shape[1], X2.shape[1])
        # K = torch.zeros(X.shape[1], X2.shape[1], device=X.device, dtype=torch.float32)
        # for i in range(0, X.shape[1], self.block_size):
        #     for j in range(0, X2.shape[1], self.block_size):
        #         X_block = X[:, i:i+self.block_size]
        #         X2_block = X2[:, j:j+self.block_size]
        #         D_block = X_sq[i:i+self.block_size].unsqueeze(1) + \
        #                   X2_sq[j:j+self.block_size].unsqueeze(0) - \
        #                   2 * torch.mm(X_block.t(), X2_block)
        #         K[i:i+self.block_size, j:j+self.block_size] = torch.exp(-self.gamma * D_block)
        D = X_sq.unsqueeze(1) + X2_sq.unsqueeze(0) - 2 * torch.mm(X.t(), X2)
        K = torch.exp(-self.gamma * D)
        return K

    def CEOD(self, X_p_list, Y_p, X_q_list, Y_q):
        """
        Compute the CEOD loss (supports large-scale data).
        Args:
            X_p_list: List of source domain features.
            Y_p: Source domain labels.
            X_q_list: List of target domain features.
            Y_q: Target domain labels.
        Returns:
            loss: Computed CEOD loss value.
        """
        total_loss = 0
        layer_num = 1  # Original code uses only the first layer

        for i in range(layer_num):
            # Flatten features and cast to float32
            X_p = self._reshape(X_p_list[i]).float()  # [N, n_features]
            X_q = self._reshape(X_q_list[i]).float()  # [M, n_features]
            Y_p_ = self._reshape(Y_p).float()  # [N, label_features]
            Y_q_ = self._reshape(Y_q).float()  # [M, label_features]

            # Random sampling to reduce computation
            # if X_p.shape[0] > self.sample_size:
            #     idx_p = torch.randperm(X_p.shape[0])[:self.sample_size]
            #     X_p = X_p[idx_p]
            #     Y_p_ = Y_p_[idx_p]
            #
            # if X_q.shape[0] > self.sample_size:
            #     idx_q = torch.randperm(X_q.shape[0])[:self.sample_size]
            #     X_q = X_q[idx_q]
            #     Y_q_ = Y_q_[idx_q]

            # Compute kernel matrices
            K_xp_xp = self.kernel(X_p, X_p)
            K_xq_xq = self.kernel(X_q, X_q)
            K_xq_xp = self.kernel(X_q, X_p)
            K_yp_yq = self.kernel(Y_p_, Y_q_)
            K_yq_yq = self.kernel(Y_q_, Y_q_)
            K_yp_yp = self.kernel(Y_p_, Y_p_)

            # Add regularization term (avoid explicit construction of identity matrix)
            K_xp_xp_reg = K_xp_xp + self.bs * self.lamda * torch.eye(K_xp_xp.size(0), device=K_xp_xp.device, dtype=torch.float32)
            K_xq_xq_reg = K_xq_xq + self.bs * self.lamda * torch.eye(K_xq_xq.size(0), device=K_xq_xq.device, dtype=torch.float32)

            # Compute inverse of regularized kernel matrices
            inv_K_xp_reg = torch.inverse(K_xp_xp_reg)
            inv_K_xq_reg = torch.inverse(K_xq_xq_reg)

            # Compute the three loss components
            term1 = torch.trace(inv_K_xp_reg @ K_yp_yp @ inv_K_xp_reg @ K_xp_xp)
            term2 = torch.trace(inv_K_xq_reg @ K_yq_yq @ inv_K_xq_reg @ K_xq_xq)
            term3 = torch.trace(inv_K_xp_reg @ K_yp_yq @ inv_K_xq_reg @ K_xq_xp)

            total_loss += (term1 + term2 - 2 * term3)

        return total_loss


