"""Evaluate a trained Stockbridge DNO checkpoint and create report outputs."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import numpy as np

try:
    import torch
    from torch.utils.data import DataLoader

    from DNO.models.DNO import DNO
    from DNO.utils25 import (LpLoss, channel_weights_from_checkpoint, corr, critical_success_index,
                             dno_arch_from_checkpoint, domain_config_from_checkpoint, flood_data, nse,
                             num_input_channels, relative_loss_per_channel, weighted_relative_loss)
except ImportError as exc:
    torch = None
    DataLoader = DNO = LpLoss = corr = critical_success_index = flood_data = nse = None
    domain_config_from_checkpoint = num_input_channels = dno_arch_from_checkpoint = None
    channel_weights_from_checkpoint = relative_loss_per_channel = weighted_relative_loss = None
    ML_IMPORT_ERROR: ImportError | None = exc
else:
    ML_IMPORT_ERROR = None


T_IN = 1
T_OUT = 24
N_CHANNELS = 3
THRESHOLDS = (0.01, 0.10, 0.50)
FORECAST_MINUTES = np.asarray([30, 60, 90, 120], dtype=np.int64)
FORECAST_INDICES = (5, 11, 17, 23)
METRIC_FIELDS = (
    "relative_lp_loss",
    "nse",
    "correlation",
    "csi_0.01m",
    "csi_0.10m",
    "csi_0.50m",
    "depth_rmse_m",
    "depth_mae_m",
    "max_observed_depth_m",
    "max_predicted_depth_m",
    "inference_time_s",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained DNO checkpoint on Stockbridge test events."
    )
    parser.add_argument("--test-dir", type=Path, required=True, help="Directory containing the test PT files")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trained checkpoint containing epoch and state_dict")
    parser.add_argument("--dem-path", type=Path, required=True, help="Georeferenced DEM raster")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for evaluation outputs")
    parser.add_argument(
        "--rain-input-scale", type=float, default=None,
        help="Rainfall multiplier used in training (read from the checkpoint when stored; legacy default 1.0)",
    )
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto",
        help="Inference device (default: auto)",
    )
    return parser.parse_args()


def resolve_rain_input_scale(checkpoint, cli_value):
    """Rain scaling must match training. New checkpoints store it; legacy ones imply 1.0."""
    stored = checkpoint.get("rain_input_scale") if isinstance(checkpoint, dict) else None
    if stored is None:
        stored = 1.0
    if cli_value is not None and float(cli_value) != float(stored):
        raise ValueError(
            f"--rain-input-scale {cli_value} differs from the value used in training ({stored})"
        )
    return float(stored)


def select_device(choice: str) -> torch.device:
    if choice == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is not available")
    if choice == "auto":
        choice = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(choice)


def finite_float(value: torch.Tensor) -> float:
    return float(value.detach().cpu().item())


def load_dem(path: Path) -> dict[str, Any]:
    try:
        import rasterio
    except ImportError as exc:
        raise RuntimeError(
            "Rasterio is required to read and validate the supplied DEM"
        ) from exc
    if not path.is_file():
        raise FileNotFoundError(f"DEM does not exist: {path}")
    with rasterio.open(path) as src:
        dem = src.read(1, masked=True)
        transform = src.transform
        bounds = src.bounds
        crs = src.crs
    if crs is None:
        raise ValueError(f"DEM has no CRS: {path}")
    affine_values = np.asarray(tuple(transform)[:6], dtype=float)
    bound_values = np.asarray(tuple(bounds), dtype=float)
    if not np.isfinite(affine_values).all():
        raise ValueError(f"DEM affine transform contains non-finite values: {transform}")
    if not np.isfinite(bound_values).all():
        raise ValueError(f"DEM bounds contain non-finite values: {bounds}")
    return {
        "array": dem,
        "transform": transform,
        "affine_values": affine_values,
        "bounds": bounds,
        "bound_values": bound_values,
        "crs": crs,
        "extent": (bounds.left, bounds.right, bounds.bottom, bounds.top),
    }


def validate_batch_shapes(x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor,
                          n_input_channels: int = 5) -> tuple[int, int]:
    if x.ndim != 6 or tuple(x.shape[3:]) != (T_OUT, T_IN, n_input_channels):
        raise ValueError(
            f"Expected input dimensions [batch, height, width, 24, 1, {n_input_channels}], "
            f"found {tuple(x.shape)}"
        )
    if y.ndim != 5 or tuple(y.shape[3:]) != (T_OUT, N_CHANNELS):
        raise ValueError(
            "Expected target dimensions [batch, height, width, 24, 3], "
            f"found {tuple(y.shape)}"
        )
    if mask.shape != y.shape:
        raise ValueError(f"Validity mask shape {tuple(mask.shape)} differs from target {tuple(y.shape)}")
    if x.shape[0] != 1 or y.shape[0] != 1:
        raise ValueError("Evaluation requires batch_size=1")
    return int(y.shape[1]), int(y.shape[2])


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def evaluate_events(
    model: DNO, dataset: flood_data, device: torch.device, dem_shape: tuple[int, int],
    channel_weights: tuple[float, ...] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, np.ndarray]]]:
    """channel_weights: the checkpoint's H, Vx, Vy loss weights (channel_weights_from_checkpoint); None or
    uniform = the original mean of the three relative losses."""
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    loss_fn = LpLoss(size_average=False)
    records: list[dict[str, Any]] = []
    arrays: dict[str, dict[str, np.ndarray]] = {}

    with torch.no_grad():
        for event_index, (x, target, mask) in enumerate(loader):
            event_path = Path(dataset.data[event_index])
            event_id = event_path.stem
            x, target, mask = x.to(device), target.to(device), mask.to(device)
            height, width = validate_batch_shapes(
                x, target, mask, n_input_channels=5 + int(getattr(dataset, "mask_channel", False)))
            if (height, width) != dem_shape:
                raise ValueError(
                    f"DEM shape {dem_shape} does not match tensor spatial shape "
                    f"{(height, width)} for {event_path.name}"
                )

            # Match DNO_main.py: mask target, reshape model output, then mask prediction.
            target = target * mask
            synchronize(device)
            start = time.perf_counter()
            prediction = model(x)
            prediction = prediction.reshape(1, height, width, T_OUT, N_CHANNELS)
            synchronize(device)
            inference_time = time.perf_counter() - start
            prediction = prediction * mask

            pred_flat = prediction.reshape(1, -1, N_CHANNELS)
            target_flat = target.reshape(1, -1, N_CHANNELS)
            depth_valid = mask[0, ..., 0].bool()
            if not bool(depth_valid.any().item()):
                raise ValueError(f"No valid water-depth values in {event_path.name}")
            pred_depth_valid = prediction[0, ..., 0][depth_valid]
            target_depth_valid = target[0, ..., 0][depth_valid]
            difference = pred_depth_valid - target_depth_valid

            record: dict[str, Any] = {
                "event_id": event_id,
                "pt_filename": event_path.name,
                "relative_lp_loss": finite_float(weighted_relative_loss(loss_fn, pred_flat, target_flat,
                                                                        channel_weights)),
                "nse": finite_float(nse(pred_flat, target_flat)),
                "correlation": finite_float(corr(pred_flat, target_flat)),
                "csi_0.01m": finite_float(critical_success_index(
                    prediction[..., 0:1].reshape(1, -1, 1), target[..., 0:1].reshape(1, -1, 1), 0.01
                )),
                "csi_0.10m": finite_float(critical_success_index(
                    prediction[..., 0:1].reshape(1, -1, 1), target[..., 0:1].reshape(1, -1, 1), 0.10
                )),
                "csi_0.50m": finite_float(critical_success_index(
                    prediction[..., 0:1].reshape(1, -1, 1), target[..., 0:1].reshape(1, -1, 1), 0.50
                )),
                "depth_rmse_m": finite_float(torch.sqrt(torch.mean(difference.square()))),
                "depth_mae_m": finite_float(torch.mean(torch.abs(difference))),
                "max_observed_depth_m": finite_float(torch.max(target_depth_valid)),
                "max_predicted_depth_m": finite_float(torch.max(pred_depth_valid)),
                "inference_time_s": inference_time,
            }
            records.append(record)

            # Reconstruct the hydraulic active-domain mask from the canonical
            # PT DEM channel using the same definition as dataset conversion:
            # the maximum DEM value is the artificial barrier elevation used
            # for inactive cells.
            source_tensor = torch.load(event_path, map_location="cpu")
            if not isinstance(source_tensor, torch.Tensor):
                raise TypeError(
                    f"Expected PT tensor for {event_path.name}, "
                    f"got {type(source_tensor).__name__}"
                )

            dem_values = source_tensor[..., 4]
            first_dem = dem_values[..., 0]
            barrier_elevation = float(first_dem.max().item())
            active_mask = first_dem != barrier_elevation

            arrays[event_id] = {
                "target_depth": target[0, ..., 0].cpu().numpy(),
                "predicted_depth": prediction[0, ..., 0].cpu().numpy(),
                "validity_mask": depth_valid.cpu().numpy(),
                "active_mask": active_mask.cpu().numpy(),
                "relative_lp_loss_by_channel": relative_loss_per_channel(
                    loss_fn, pred_flat, target_flat)[0].double().cpu().numpy(),
            }
    return records, arrays


def write_metrics(path: Path, records: list[dict[str, Any]]) -> None:
    fields = ("event_id", "pt_filename", *METRIC_FIELDS)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def metric_text(record: dict[str, Any]) -> str:
    values = [f"event_id: {record['event_id']}", f"pt_filename: {record['pt_filename']}"]
    values.extend(f"{name}: {record[name]:.10g}" for name in METRIC_FIELDS)
    return "\n".join(values)


def write_summary(path: Path, epoch: Any, records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    ranked = sorted(records, key=lambda row: row["relative_lp_loss"])
    selected = {"best": ranked[0], "representative (median)": ranked[len(ranked) // 2], "worst": ranked[-1]}
    lines = [f"Checkpoint epoch: {epoch}", f"Number of test events: {len(records)}"]
    for label, record in selected.items():
        lines.extend(("", f"{label.title()} event", metric_text(record)))
    for statistic, function in (("Mean", np.mean), ("Median", np.median)):
        lines.extend(("", f"{statistic} metrics across all events"))
        for name in METRIC_FIELDS:
            lines.append(f"{name}: {function([row[name] for row in records]):.10g}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return selected


def map_axis(ax: plt.Axes, extent: tuple[float, float, float, float]) -> None:
    ax.set_xlabel("British National Grid easting (m)")
    ax.set_ylabel("British National Grid northing (m)")
    ax.set_aspect("equal")
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])


def masked_depth_arrays(event: dict[str, np.ndarray], dem: np.ma.MaskedArray) -> tuple[np.ma.MaskedArray, ...]:
    hydraulic_valid = event["validity_mask"].all(axis=-1)
    valid = hydraulic_valid & event["active_mask"]
    target_max = np.max(event["target_depth"], axis=-1)
    predicted_max = np.max(event["predicted_depth"], axis=-1)
    return (
        np.ma.masked_where(~valid, target_max),
        np.ma.masked_where(~valid, predicted_max),
        np.ma.masked_where(~valid, np.abs(predicted_max - target_max)),
        valid,
    )


def plot_max_depth(
    path: Path, event_id: str, target: np.ma.MaskedArray, predicted: np.ma.MaskedArray,
    error: np.ma.MaskedArray, dem: np.ma.MaskedArray,
    extent: tuple[float, float, float, float]
) -> None:
    """Plot standardised maximum-depth and error maps."""

    dry_threshold_m = 0.01
    depth_vmax_m = 0.60
    error_vmax_m = 0.55

    depth_cmap = plt.get_cmap("Blues").copy()
    depth_cmap.set_bad((1, 1, 1, 0))

    error_cmap = plt.get_cmap("Reds").copy()
    error_cmap.set_bad((1, 1, 1, 0))

    # Visual catchment footprint comes from the DEM.
    catchment_mask = ~np.ma.getmaskarray(dem)

    fig, axes = plt.subplots(
        1, 3,
        figsize=(14.5, 4.8),
        constrained_layout=True,
        sharex=True,
        sharey=True,
    )

    # Draw the full catchment first, including hydraulically inactive
    # barriers/buildings, so they do not appear as distracting white holes.
    catchment = np.ma.masked_where(
        ~catchment_mask,
        np.ones(catchment_mask.shape, dtype=float),
    )

    for ax in axes:
        ax.imshow(
            catchment,
            origin="upper",
            extent=extent,
            aspect="equal",
            cmap=ListedColormap(["#F3E8CF"]),
            interpolation="nearest",
        )

    # Show only wet depth cells over the beige catchment.
    target_shown = np.ma.masked_where(
        np.ma.getmaskarray(target) | (target < dry_threshold_m),
        target,
    )
    predicted_shown = np.ma.masked_where(
        np.ma.getmaskarray(predicted) | (predicted < dry_threshold_m),
        predicted,
    )

    target_image = axes[0].imshow(
        target_shown,
        origin="upper",
        extent=extent,
        aspect="equal",
        cmap=depth_cmap,
        vmin=0.0,
        vmax=depth_vmax_m,
        interpolation="nearest",
    )

    axes[1].imshow(
        predicted_shown,
        origin="upper",
        extent=extent,
        aspect="equal",
        cmap=depth_cmap,
        vmin=0.0,
        vmax=depth_vmax_m,
        interpolation="nearest",
    )

    # Error is shown only where CityCAT or DNO predicts wet conditions.
    wet_union = (
        (~np.ma.getmaskarray(target) & (target >= dry_threshold_m))
        | (~np.ma.getmaskarray(predicted) & (predicted >= dry_threshold_m))
    )

    error_shown = np.ma.masked_where(
        (~wet_union) | np.ma.getmaskarray(error),
        error,
    )

    error_image = axes[2].imshow(
        error_shown,
        origin="upper",
        extent=extent,
        aspect="equal",
        cmap=error_cmap,
        vmin=0.0,
        vmax=error_vmax_m,
        interpolation="nearest",
    )

    axes[0].set_title("CityCAT maximum water depth")
    axes[1].set_title("DNO maximum water depth")
    axes[2].set_title("Absolute maximum-depth error")

    for column, ax in enumerate(axes):
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_xlabel("Easting (m)")
        ax.tick_params(axis="both", labelsize=8)

        if column == 0:
            ax.set_ylabel("Northing (m)")
        else:
            ax.tick_params(axis="y", labelleft=False)

    depth_cbar = fig.colorbar(
        target_image,
        ax=axes[:2],
        orientation="vertical",
        fraction=0.035,
        pad=0.02,
        extend="max",
    )
    depth_cbar.set_label("Water depth (m)")

    error_cbar = fig.colorbar(
        error_image,
        ax=axes[2],
        orientation="vertical",
        fraction=0.07,
        pad=0.02,
        extend="max",
    )
    error_cbar.set_label("Absolute error (m)")

    fig.suptitle(
        f"Maximum depth comparison — {event_id}",
        fontsize=14,
    )

    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_extent(
    path: Path, event_id: str, threshold: float, event: dict[str, np.ndarray],
    valid: np.ndarray, extent: tuple[float, float, float, float]
) -> None:
    observed = np.max(event["target_depth"], axis=-1) > threshold
    predicted = np.max(event["predicted_depth"], axis=-1) > threshold
    classes = np.zeros(valid.shape, dtype=np.int8)
    classes[valid & ~observed & ~predicted] = 1
    classes[valid & observed & predicted] = 2
    classes[valid & ~observed & predicted] = 3
    classes[valid & observed & ~predicted] = 4
    shown = np.ma.masked_where(classes == 0, classes)
    colors = ["#eeeeee", "#2ca02c", "#ff7f0e", "#d62728"]
    labels = ["True negative", "True positive", "False positive", "False negative"]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5], cmap.N)
    fig, ax = plt.subplots(figsize=(7, 7), constrained_layout=True)
    ax.imshow(shown, origin="upper", extent=extent, cmap=cmap, norm=norm, interpolation="nearest")
    ax.set_title(f"Flood extent at {threshold:.2f} m — event {event_id}")
    map_axis(ax, extent)
    ax.legend(handles=[Patch(facecolor=color, label=label) for color, label in zip(colors, labels)], loc="best")
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_temporal(
    path: Path, event_id: str, event: dict[str, np.ndarray], dem: np.ma.MaskedArray,
    extent: tuple[float, float, float, float]
) -> None:
    """Plot standardised temporal water-depth snapshots for CityCAT and DNO."""
    spatial_valid = event["validity_mask"].all(axis=-1) & event["active_mask"]

    # Common visualisation contract used for Stockbridge model comparisons.
    dry_threshold_m = 0.01
    depth_vmin_m = 0.0
    depth_vmax_m = 0.60

    fig, axes = plt.subplots(
        2,
        4,
        figsize=(14.5, 6.8),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )

    cmap = plt.get_cmap("Blues").copy()
    # Masked/dry water cells must be transparent so the beige
    # catchment background remains visible underneath.
    cmap.set_bad((1, 1, 1, 0))

    image = None

    for column, (index, minutes) in enumerate(
        zip(FORECAST_INDICES, FORECAST_MINUTES)
    ):
        for row, key in enumerate(("target_depth", "predicted_depth")):
            values = event[key][..., index]

            ax = axes[row, column]

            # Base layer: show the valid catchment in a light beige colour.
            # Catchment/background is defined by the DEM footprint, not by
            # the hydraulic active-cell mask. This preserves the full
            # Stockbridge catchment outline behind the water predictions.
            catchment_mask = ~np.ma.getmaskarray(dem)
            catchment = np.ma.masked_where(
                ~catchment_mask,
                np.ones_like(values),
            )
            ax.imshow(
                catchment,
                origin="upper",
                extent=extent,
                aspect="equal",
                cmap=ListedColormap(["#F3E8CF"]),
                interpolation="nearest",
            )

            # Water layer: dry cells remain transparent so the catchment
            # background stays visible.
            shown = np.ma.masked_where(
                (~spatial_valid) | (~np.isfinite(values)) | (values < dry_threshold_m),
                values,
            )

            image = ax.imshow(
                shown,
                origin="upper",
                extent=extent,
                aspect="equal",
                cmap=cmap,
                vmin=depth_vmin_m,
                vmax=depth_vmax_m,
                interpolation="nearest",
            )

            ax.set_xlim(extent[0], extent[1])
            ax.set_ylim(extent[2], extent[3])

            # Time is communicated once, in the column headings.
            if row == 0:
                ax.set_title(f"{minutes} min", fontsize=11)

            # Keep the coordinate system but avoid repeating labels everywhere.
            if column == 0:
                ax.set_ylabel("Northing (m)")
            else:
                ax.tick_params(axis="y", labelleft=False)

            if row == 1:
                ax.set_xlabel("Easting (m)")
            else:
                ax.tick_params(axis="x", labelbottom=False)

            ax.tick_params(axis="both", labelsize=8)

    # Architecture/reference labels act as row headings.
    axes[0, 0].text(
        -0.27,
        0.5,
        "CityCAT",
        transform=axes[0, 0].transAxes,
        rotation=90,
        va="center",
        ha="center",
        fontsize=12,
        fontweight="bold",
    )
    axes[1, 0].text(
        -0.27,
        0.5,
        "DNO",
        transform=axes[1, 0].transAxes,
        rotation=90,
        va="center",
        ha="center",
        fontsize=12,
        fontweight="bold",
    )

    cbar = fig.colorbar(
        image,
        ax=axes,
        orientation="vertical",
        fraction=0.025,
        pad=0.02,
        extend="max",
    )
    cbar.set_label("Water depth (m)")

    fig.suptitle(
        f"Temporal evolution of water depth — {event_id}",
        fontsize=14,
    )

    fig.savefig(path, dpi=300)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if ML_IMPORT_ERROR is not None:
        raise RuntimeError(
            "PyTorch and the repository DNO modules are required for evaluation"
        ) from ML_IMPORT_ERROR
    for label, path in (("test directory", args.test_dir), ("checkpoint", args.checkpoint)):
        exists = path.is_dir() if label == "test directory" else path.is_file()
        if not exists:
            raise FileNotFoundError(f"{label.title()} does not exist: {path}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = select_device(args.device)
    dem_info = load_dem(args.dem_path)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    if not isinstance(checkpoint, dict) or "epoch" not in checkpoint or "state_dict" not in checkpoint:
        raise ValueError("Checkpoint must be a dictionary containing 'epoch' and 'state_dict'")
    rain_input_scale = resolve_rain_input_scale(checkpoint, args.rain_input_scale)
    print(f"rain_input_scale: {rain_input_scale:g}")

    dataset = flood_data(
        path_root=args.test_dir, T_in=T_IN, T_out=T_OUT, train=False, strategy="oneshot",
        rain_input_scale=rain_input_scale, **domain_config_from_checkpoint(checkpoint),
    )
    if len(dataset.data) == 0:
        raise ValueError(f"No test PT events found in {args.test_dir}")
    print(f"Test events found: {len(dataset.data)}")

    if not isinstance(checkpoint["state_dict"], dict):
        raise TypeError("Checkpoint 'state_dict' must be a state dictionary")
    arch = dno_arch_from_checkpoint(checkpoint)  # width 10, no local branch for checkpoints without the keys
    model = DNO(num_channels=num_input_channels(domain_config_from_checkpoint(checkpoint)["mask_channel"]),
                width=arch["dno_width"], initial_step=1, pad=False, factor=1,
                local_branch=arch["local_branch"]).to(device)
    try:
        model.load_state_dict(checkpoint["state_dict"], strict=True)
    except RuntimeError as exc:
        raise RuntimeError(f"Checkpoint state_dict is incompatible with the required DNO configuration: {exc}") from exc
    model.eval()

    records, event_arrays = evaluate_events(model, dataset, device, dem_info["array"].shape,
                                            channel_weights_from_checkpoint(checkpoint))
    write_metrics(args.output_dir / "dno_test_event_metrics.csv", records)
    selected = write_summary(
        args.output_dir / "dno_representative_event_summary.txt", checkpoint["epoch"], records
    )
    representative_id = selected["representative (median)"]["event_id"]
    representative = event_arrays[representative_id]
    target_max, predicted_max, absolute_error, spatial_valid = masked_depth_arrays(
        representative, dem_info["array"]
    )

    plot_max_depth(
        args.output_dir / "dno_max_depth_comparison.png", representative_id,
        target_max, predicted_max, absolute_error,
        dem_info["array"], dem_info["extent"],
    )
    for threshold, filename in zip(
        THRESHOLDS,
        ("dno_flood_extent_001m.png", "dno_flood_extent_010m.png", "dno_flood_extent_050m.png"),
    ):
        plot_extent(
            args.output_dir / filename, representative_id, threshold,
            representative, spatial_valid, dem_info["extent"],
        )
    plot_temporal(
        args.output_dir / "dno_temporal_evolution.png", representative_id,
        representative, dem_info["array"], dem_info["extent"],
    )

    np.savez_compressed(
        args.output_dir / "dno_representative_prediction.npz",
        event_id=np.asarray(representative_id),
        target_depth=representative["target_depth"],
        predicted_depth=representative["predicted_depth"],
        validity_mask=representative["validity_mask"],
        active_mask=representative["active_mask"],
        target_max_depth=target_max.filled(np.nan),
        predicted_max_depth=predicted_max.filled(np.nan),
        absolute_max_depth_error=absolute_error.filled(np.nan),
        affine_transform=dem_info["affine_values"],
        raster_bounds=dem_info["bound_values"],
        crs=np.asarray(str(dem_info["crs"])),
        forecast_minutes=FORECAST_MINUTES,
    )
    print(f"Evaluated {len(records)} events on {device}; outputs written to {args.output_dir}")


if __name__ == "__main__":
    main()
