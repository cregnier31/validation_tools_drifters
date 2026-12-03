#!/usr/bin/env python3
"""Inspect and plot all Boolean masks from the published ocean mask NetCDF."""
import argparse
from pathlib import Path
import numpy as np
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature


def plot_regime_map(masks, output):
    """Single global map of the five dynamical regimes used in the summary."""
    from matplotlib.patches import Patch
    regimes = [
        ("boundarycurrents_processes_mask", "Boundary currents", "#d73027"),
        ("equator_processes_mask", "Equator", "#e6ab02"),
        ("gyres_processes_mask", "Gyres", "#3288bd"),
        ("acc_processes_mask", "ACC", "#7b3294"),
        ("remaining_processes_mask", "Remaining", "#b8d9c2"),
    ]
    fields = dict(masks)
    arrays = [fields[key] for key, _, _ in regimes]
    active = np.stack([np.asarray(a.values) == 1 for a in arrays])
    count = active.sum(axis=0)
    codes = np.where(count == 1, active.argmax(axis=0) + 1, np.nan)
    codes[count > 1] = 6
    colors = [color for _, _, color in regimes] + ["#333333"]
    fig, ax = plt.subplots(figsize=(16, 9), subplot_kw={"projection": ccrs.EckertIV()})
    ax.set_global()
    ax.set_facecolor("white")
    ax.pcolormesh(arrays[0].lon, arrays[0].lat, codes,
                  transform=ccrs.PlateCarree(), shading="auto",
                  cmap=matplotlib.colors.ListedColormap(colors),
                  vmin=0.5, vmax=6.5)
    ax.add_feature(cfeature.LAND.with_scale("110m"), facecolor="0.85", zorder=2)
    ax.coastlines(resolution="110m", linewidth=0.4, zorder=3)
    ax.set_title("Ocean dynamical regimes", fontsize=24, pad=15)
    handles = [Patch(facecolor=color, label=label) for _, label, color in regimes]
    if np.any(count > 1):
        handles.append(Patch(facecolor=colors[-1], label="Overlapping masks"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               bbox_to_anchor=(0.5, 0.075), fontsize=15, frameon=False)
    fig.text(0.5, 0.04, "Source: published ocean basin and dynamical masks (Martínez-Moreno et al.)",
             ha="center", fontsize=11)
    fig.subplots_adjust(left=0.025, right=0.975, top=0.90, bottom=0.16)
    fig.savefig(output, dpi=300)
    plt.close(fig)
    print(f"Saved {output}; overlapping cells: {np.count_nonzero(count > 1)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mask", type=Path, default=Path(
        "/scratch/cregnier/WORK_lagrangian/REGIONS/ocean_basins_and_dynamical_masks.nc"))
    parser.add_argument("--output", type=Path, default=Path("imgs/AdvectionRK4/regional/dynamical_masks"))
    parser.add_argument("--regimes-only", action="store_true", help="Only plot the combined five-regime map")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with xr.open_dataset(args.mask) as ds:
        masks = []
        for name, da in ds.data_vars.items():
            if set(da.dims) != {"lat", "lon"}:
                continue
            da = da.transpose("lat", "lon")
            values = np.asarray(da.values)
            finite = values[np.isfinite(values)]
            if not finite.size or not np.isin(finite, [0, 1]).all():
                print(f"Skipping non-Boolean field: {name}")
                continue
            da = da.assign_coords(lon=(da.lon + 180) % 360 - 180).sortby("lon").sortby("lat")
            masks.append((name, da))
            print(f"{name}: {np.count_nonzero(values == 1)} active cells; "
                  f"{np.count_nonzero(values == 0)} inactive cells")
        if not masks:
            raise ValueError("No Boolean lat/lon masks found")
        plot_regime_map(masks, args.output / "dynamical_regimes_map.png")
        if args.regimes_only:
            return
        for start in range(0, len(masks), 6):
            subset = masks[start:start + 6]
            fig, axes = plt.subplots((len(subset) + 1) // 2, 2,
                                     figsize=(16, 3.8 * ((len(subset) + 1) // 2)),
                                     subplot_kw={"projection": ccrs.EckertIV()},
                                     squeeze=False)
            for ax, (name, da) in zip(axes.flat, subset):
                ax.set_global()
                ax.set_facecolor("#edf2f5")
                ax.pcolormesh(da.lon, da.lat, da.where(da == 1),
                              transform=ccrs.PlateCarree(), shading="auto",
                              cmap=matplotlib.colors.ListedColormap(["#2166ac"]),
                              vmin=0, vmax=1)
                ax.add_feature(cfeature.LAND.with_scale("110m"), facecolor="0.8")
                ax.coastlines(resolution="110m", linewidth=0.4)
                ax.set_title(da.attrs.get("long_name", name.replace("_", " ")), fontsize=15)
            for ax in list(axes.flat)[len(subset):]:
                ax.set_visible(False)
            fig.suptitle("Published ocean basin and dynamical masks — active cells in blue", fontsize=18)
            fig.tight_layout(rect=(0, 0, 1, 0.94))
            output = args.output / f"ocean_masks_{start // 6 + 1:02d}.png"
            fig.savefig(output, dpi=250)
            plt.close(fig)
            print(f"Saved {output}")


if __name__ == "__main__":
    main()
