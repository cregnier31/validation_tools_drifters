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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mask", type=Path, default=Path(
        "/scratch/cregnier/WORK_lagrangian/REGIONS/ocean_basins_and_dynamical_masks.nc"))
    parser.add_argument("--output", type=Path, default=Path("imgs/AdvectionRK4/regional/dynamical_masks"))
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
