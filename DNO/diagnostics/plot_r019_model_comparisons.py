from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
import torch
from matplotlib.colors import ListedColormap


HOME = Path.home()

# ---------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------

R019_PT = (
    HOME
    / "flood/02_data/CityCAT_Winchester/pt/"
    / "stockbridge_phase2plus3_300_v01/test/"
    / "R019_stockbridge_T000_T024.pt"
)

DEM_PATH = (
    HOME
    / "flood/10_qgis_projects/Winchester/02_rasters/"
    / "stockbridge_dem_subcatchment_candidate_v01.tif"
)

DNO100_NPZ = (
    HOME
    / "flood/03_outputs/UrbanFloodCast/"
    / "historical_dno100_r019/"
    / "R019_dno_max_depth_maps.npz"
)

DNO300_NPZ = (
    HOME
    / "flood/03_outputs/UrbanFloodCast/"
    / "local_dno300_corrected/"
    / "r019_verified_corrected_v01/"
    / "R019_dno_max_depth_maps.npz"
)

URNN300_NPZ = (
    HOME
    / "flood/03_outputs/Stockbridge-URNN/"
    / "local_r019_300/"
    / "001_R019_stockbridge_T000_T024_maps.npz"
)

OUTPUT_DIR = (
    HOME
    / "flood/03_outputs/presentations/2026-10_presentation_figures/"
    / "corrected_r019_comparisons"
)

# ---------------------------------------------------------------------
# Visual contract
# ---------------------------------------------------------------------

DRY_THRESHOLD_M = 0.01
DEPTH_VMAX_M = 0.60
ERROR_VMAX_M = 0.55
DRY_COLOR = "#F3E8CF"


def load_masks():
    tensor = torch.load(R019_PT, map_location="cpu")

    dem_values = tensor[..., 4]
    first_dem = dem_values[..., 0]

    barrier_elevation = float(first_dem.max().item())
    active_mask = (first_dem != barrier_elevation).cpu().numpy()

    with rasterio.open(DEM_PATH) as src:
        dem = src.read(1, masked=True)
        bounds = src.bounds

    catchment_mask = ~np.ma.getmaskarray(dem)

    extent = (
        float(bounds.left),
        float(bounds.right),
        float(bounds.bottom),
        float(bounds.top),
    )

    print(f"Barrier elevation: {barrier_elevation}")
    print(f"Active hydraulic cells: {active_mask.sum()}")
    print(f"Inactive hydraulic cells: {(~active_mask).sum()}")

    return active_mask, catchment_mask, extent


def load_dno(path):
    z = np.load(path)

    return {
        "target": z["target_max_m"].astype(float),
        "prediction": z["pred_max_m"].astype(float),
    }


def load_urnn(path):
    z = np.load(path)

    target = z["target_m"].astype(float)
    pred = z["pred_m"].astype(float)

    return {
        "target": np.nanmax(target, axis=0),
        "prediction": np.nanmax(pred, axis=0),
    }


def prepare_depth(values, active_mask):
    return np.ma.masked_where(
        (~active_mask)
        | (~np.isfinite(values))
        | (values < DRY_THRESHOLD_M),
        values,
    )


def prepare_error(target, prediction, active_mask):
    error = np.abs(prediction - target)

    wet_union = (
        (target >= DRY_THRESHOLD_M)
        | (prediction >= DRY_THRESHOLD_M)
    )

    return np.ma.masked_where(
        (~active_mask)
        | (~wet_union)
        | (~np.isfinite(error)),
        error,
    )


def draw_background(ax, catchment_mask, extent):
    background = np.ma.masked_where(
        ~catchment_mask,
        np.ones(catchment_mask.shape, dtype=float),
    )

    ax.imshow(
        background,
        origin="upper",
        extent=extent,
        aspect="equal",
        cmap=ListedColormap([DRY_COLOR]),
        interpolation="nearest",
    )


def clean_axis(ax, extent, row, col):
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.tick_params(axis="both", labelsize=8)

    if row == 1:
        ax.set_xlabel("Easting (m)")
    else:
        ax.tick_params(axis="x", labelbottom=False)

    if col == 0:
        ax.set_ylabel("Northing (m)")
    else:
        ax.tick_params(axis="y", labelleft=False)


def plot_two_model_comparison(
    output_path,
    title,
    row1_label,
    row1,
    row2_label,
    row2,
    active_mask,
    catchment_mask,
    extent,
):
    depth_cmap = plt.get_cmap("Blues").copy()
    depth_cmap.set_bad((1, 1, 1, 0))

    error_cmap = plt.get_cmap("Reds").copy()
    error_cmap.set_bad((1, 1, 1, 0))

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(13.8, 8.0),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )

    models = [
        (row1_label, row1),
        (row2_label, row2),
    ]

    depth_image = None
    error_image = None

    for row_index, (label, model) in enumerate(models):

        target = model["target"]
        prediction = model["prediction"]

        target_shown = prepare_depth(target, active_mask)
        prediction_shown = prepare_depth(prediction, active_mask)
        error_shown = prepare_error(target, prediction, active_mask)

        for ax in axes[row_index]:
            draw_background(ax, catchment_mask, extent)

        depth_image = axes[row_index, 0].imshow(
            target_shown,
            origin="upper",
            extent=extent,
            aspect="equal",
            cmap=depth_cmap,
            vmin=0.0,
            vmax=DEPTH_VMAX_M,
            interpolation="nearest",
        )

        axes[row_index, 1].imshow(
            prediction_shown,
            origin="upper",
            extent=extent,
            aspect="equal",
            cmap=depth_cmap,
            vmin=0.0,
            vmax=DEPTH_VMAX_M,
            interpolation="nearest",
        )

        error_image = axes[row_index, 2].imshow(
            error_shown,
            origin="upper",
            extent=extent,
            aspect="equal",
            cmap=error_cmap,
            vmin=0.0,
            vmax=ERROR_VMAX_M,
            interpolation="nearest",
        )

        axes[row_index, 0].text(
            -0.24,
            0.5,
            label,
            transform=axes[row_index, 0].transAxes,
            rotation=90,
            va="center",
            ha="center",
            fontsize=12,
            fontweight="bold",
        )

        for col in range(3):
            clean_axis(
                axes[row_index, col],
                extent,
                row_index,
                col,
            )

    axes[0, 0].set_title("CityCAT maximum depth")
    axes[0, 1].set_title("Model maximum depth")
    axes[0, 2].set_title("Absolute error")

    fig.colorbar(
        depth_image,
        ax=axes[:, :2],
        fraction=0.022,
        pad=0.015,
        extend="max",
        label="Water depth (m)",
    )

    fig.colorbar(
        error_image,
        ax=axes[:, 2],
        fraction=0.045,
        pad=0.015,
        extend="max",
        label="Absolute error (m)",
    )

    fig.suptitle(
        title,
        fontsize=15,
        fontweight="bold",
    )

    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    print(f"Saved: {output_path}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    active_mask, catchment_mask, extent = load_masks()

    dno100 = load_dno(DNO100_NPZ)
    dno300 = load_dno(DNO300_NPZ)
    urnn300 = load_urnn(URNN300_NPZ)

    print()
    print("===== PLOT INPUT AUDIT =====")
    print("DNO100:", DNO100_NPZ)
    print("  prediction max:", np.nanmax(dno100["prediction"]))
    print("DNO300 corrected:", DNO300_NPZ)
    print("  prediction max:", np.nanmax(dno300["prediction"]))
    print("U-RNN300:", URNN300_NPZ)
    print("  prediction max:", np.nanmax(urnn300["prediction"]))
    print("============================")
    print()

    plot_two_model_comparison(
        OUTPUT_DIR / "R019_DNO100_vs_DNO300_corrected.png",
        "DNO — historical 100-event vs corrected 300-event experiment — R019",
        "DNO 100",
        dno100,
        "DNO 300 corrected",
        dno300,
        active_mask,
        catchment_mask,
        extent,
    )

    plot_two_model_comparison(
        OUTPUT_DIR / "R019_DNO300_corrected_vs_URNN300.png",
        "Surrogate comparison — corrected 300-event experiments — R019",
        "DNO 300 corrected",
        dno300,
        "U-RNN 300",
        urnn300,
        active_mask,
        catchment_mask,
        extent,
    )


if __name__ == "__main__":
    main()
