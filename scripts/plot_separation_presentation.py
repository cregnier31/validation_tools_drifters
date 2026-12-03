#!/usr/bin/env python3
"""Presentation figures from existing annual NetCDF and diagnostic pickles."""
import argparse
import pickle
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
import numpy as np
import xarray as xr
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from matplotlib.ticker import FixedLocator
from scipy.ndimage import gaussian_filter1d


def load(path):
    with path.open("rb") as f:
        return pickle.load(f)


def separation_samples(results, day):
    chunks = []
    for record in results:
        if not record or "sep_dist_daily" not in record:
            continue
        a = np.asarray(record["sep_dist_daily"], dtype=float)
        if a.ndim and a.shape[-1] >= day:
            chunks.append(a.reshape(-1, a.shape[-1])[:, day - 1])
    if not chunks:
        raise ValueError(f"No separation data for day {day}")
    a = np.concatenate(chunks)
    a = a[np.isfinite(a) & (a >= 0)]
    if not a.size:
        raise ValueError(f"No valid separation samples for day {day}")
    return a


def plot_histograms(gloens, glo12, output, glo12_025=None):
    systems = [("GLOENS", gloens, "-"), ("GLO12", glo12, "--")]
    if glo12_025 is not None:
        systems.append(("GLO12_025", glo12_025, "-."))
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = {1: "#d62728", 3: "#1f77b4", 9: "#2ca02c"}
    bins = np.arange(0, 151, 1)
    centers = (bins[:-1] + bins[1:]) / 2
    for name, results, style in systems:
        for day, color in colors.items():
            a = separation_samples(results, day)
            freq = gaussian_filter1d(np.histogram(a, bins=bins)[0] / a.size,
                                     sigma=1.5, mode="reflect")
            ax.plot(centers, freq, color=color, linestyle=style, lw=2.5)
            print(f"{name} day {day}: n={a.size}, peak={centers[freq.argmax()]:.1f} km")
    ax.set(xlim=(0, 150), xlabel="Separation distance (km)", ylabel="Frequency per 1 km bin",
           title=" vs ".join(name for name, _, _ in systems) + " — separation distributions in 2024")
    ax.set_yscale("function", functions=(np.sqrt, np.square))
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    ax.tick_params(labelsize=12)
    ax.xaxis.label.set_size(14)
    ax.yaxis.label.set_size(14)
    lead = ax.legend(handles=[Line2D([0], [0], color=c, lw=2.5, label=f"Day {d}")
                              for d, c in colors.items()], loc="upper right", fontsize=12)
    ax.add_artist(lead)
    ax.legend(handles=[Line2D([0], [0], color="black", lw=2.5, ls=s, label=n)
                       for n, _, s in systems],
              loc="center right", fontsize=12)
    fig.text(0.5, 0.02, "System-specific valid samples; normalization includes distances above 150 km.",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(output, dpi=300)
    plt.close(fig)


def observation_counts(results, day, lon_edges, lat_edges):
    counts = np.zeros((len(lat_edges)-1, len(lon_edges)-1))
    for record in results:
        if not record:
            continue
        diag = record.get("liu_diagnostics_daily", {})
        if not all(k in diag for k in ("observed_lon", "observed_lat")):
            raise ValueError("Observed coordinates missing from annual diagnostics")
        lon, lat = [np.asarray(diag[k], dtype=float) for k in ("observed_lon", "observed_lat")]
        if lon.shape != lat.shape:
            raise ValueError("Observed coordinate shapes differ")
        if lon.ndim == 1:
            lon, lat = lon[None, :], lat[None, :]
        if lon.shape[-1] < day:
            continue
        x, y = lon[..., day-1].ravel(), lat[..., day-1].ravel()
        valid = np.isfinite(x) & np.isfinite(y) & (np.abs(y) <= 90)
        counts += np.histogram2d(y[valid], (x[valid]+180)%360-180,
                                 bins=(lat_edges, lon_edges))[0]
    if not counts.any():
        raise ValueError("No observed positions available")
    return lon_edges, lat_edges, counts


def gridded_separation(results, day):
    """Reconstruct the annual count-weighted map on the original global grid."""
    total = count = None
    for record in results:
        if record is None:
            continue
        sums = np.asarray(record["sum_sep"], dtype=float)
        counts = np.asarray(record["count_sep"], dtype=float)
        if sums.ndim != 3 or sums.shape != counts.shape:
            raise ValueError("Expected gridded (lat, lon, leadtime) sums and counts")
        if sums.shape[-1] < day:
            continue
        sums, counts = sums[..., day-1], counts[..., day-1]
        valid = np.isfinite(sums) & np.isfinite(counts) & (counts > 0)
        if total is None:
            total, count = np.zeros_like(sums), np.zeros_like(counts)
        if sums.shape != total.shape:
            raise ValueError("Inconsistent spatial grid across cycles")
        total += np.where(valid, sums, 0)
        count += np.where(valid, counts, 0)
    if total is None or not np.any(count > 0):
        raise ValueError(f"No gridded separation samples for day {day}")
    ny, nx = total.shape
    if nx != 2 * ny:
        raise ValueError("Expected global regular latitude-longitude grid")
    res = 180 / ny
    mean = np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)
    return xr.DataArray(mean, dims=("lat", "lon"),
                        coords={"lat": -90 + (np.arange(ny)+0.5)*res,
                                "lon": -180 + (np.arange(nx)+0.5)*res})


def plot_maps(nc, results, day, output):
    if nc is None:
        da = gridded_separation(results, day)
    else:
        with xr.open_dataset(nc, decode_times=False) as ds:
            da = ds["mean_separation_distance"].isel(leadtime=day-1).transpose("lat", "lon").load()
    if not np.isfinite(da.values).any():
        raise ValueError(f"No finite mean separation values for day {day}")

    da = da.assign_coords(lon=(da.lon + 180) % 360 - 180).sortby("lon").sortby("lat")

    def cell_edges(centers):
        centers = np.asarray(centers, dtype=float)
        steps = np.diff(centers)
        if len(steps) == 0 or not np.allclose(steps, steps[0]) or steps[0] <= 0:
            raise ValueError("Expected regular spatial grid")
        return np.r_[centers - steps[0]/2, centers[-1] + steps[0]/2]

    x, y = cell_edges(da.lon), cell_edges(da.lat)
    if not np.allclose([x[0], x[-1], y[0], y[-1]], [-180, 180, -90, 90]):
        raise ValueError("Expected global separation grid")
    x, y, counts = observation_counts(results, day, x, y)
    grid_label = f"{x[1]-x[0]:g}° × {y[1]-y[0]:g}°"

    def setup(ax):
        ax.set_global()
        ax.add_feature(cfeature.LAND.with_scale("110m"), facecolor="0.82", zorder=2)
        ax.coastlines(resolution="110m", linewidth=0.5, zorder=3)
        gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                          linewidth=0.45, color="0.45", alpha=0.55,
                          linestyle="--", x_inline=False, y_inline=False)
        gl.xlocator = FixedLocator(np.arange(-180, 180, 30))
        gl.ylocator = FixedLocator(np.arange(-80, 81, 20))
        gl.xformatter = LongitudeFormatter(dateline_direction_label=True)
        gl.yformatter = LatitudeFormatter()
        gl.top_labels = False
        gl.right_labels = False
        gl.geo_labels = False
        gl.rotate_labels = False
        gl.xlabel_style = {"size": 11, "weight": "bold"}
        gl.ylabel_style = {"size": 11, "weight": "bold"}
        gl.xpadding = 5
        gl.ypadding = 5

    def density(fig, ax):
        setup(ax)
        im = ax.pcolormesh(x, y, np.ma.masked_less_equal(counts, 0),
                           transform=ccrs.PlateCarree(), cmap="viridis",
                           norm=LogNorm(vmin=1, vmax=max(2, counts.max())))
        ax.set_title(f"Observed SVP positions — Day {day} (n={int(counts.sum()):,})", fontsize=16)
        fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.10, shrink=0.65,
                     label=f"Observed endpoints per {grid_label} cell")

    def separation(fig, ax):
        setup(ax)
        im = ax.pcolormesh(x, y, da, transform=ccrs.PlateCarree(),
                           cmap="rainbow", vmin=0, vmax=80 if day == 3 else 100, shading="auto")
        ax.set_title(f"GLOENS — mean separation at Day {day}", fontsize=16)
        fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.10, shrink=0.65,
                     extend="max", label="Mean separation (km)")

    projection = {"projection": ccrs.EckertIV(central_longitude=210)}
    fig, axes = plt.subplots(2, 1, figsize=(12, 12), subplot_kw=projection)
    density(fig, axes[0])
    separation(fig, axes[1])
    fig.subplots_adjust(left=0.09, right=0.96, top=0.95, bottom=0.07, hspace=0.35)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    for draw, name in [(density, f"observation_density_day{day}.png"),
                       (separation, f"GLOENS_mean_separation_day{day}.png")]:
        fig, ax = plt.subplots(figsize=(12, 6.8), subplot_kw=projection)
        draw(fig, ax)
        fig.savefig(output.parent / name, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {output.parent / name}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gloens-nc", type=Path, help="Optional gridded NetCDF; otherwise reconstruct from pickle")
    p.add_argument("--gloens-pickle", required=True, type=Path)
    p.add_argument("--glo12-pickle", required=True, type=Path)
    p.add_argument("--glo12-025-pickle", type=Path, help="Optional coarsened GLO12 annual diagnostics")
    p.add_argument("--histograms-only", action="store_true", help="Skip map generation")
    p.add_argument("--map-day", type=int, default=3, choices=[1, 3, 9])
    p.add_argument("--output", type=Path, default=Path("imgs/AdvectionRK4/presentation"))
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    gloens, glo12 = load(a.gloens_pickle), load(a.glo12_pickle)
    glo12_025 = load(a.glo12_025_pickle) if a.glo12_025_pickle else None
    if not a.histograms_only:
        plot_maps(a.gloens_nc, gloens, a.map_day,
                  a.output / f"separation_day{a.map_day}_observation_density.png")
    filename = ("separation_distribution_GLOENS_vs_GLO12_vs_GLO12_025.png"
                if glo12_025 is not None else "separation_distribution_GLOENS_vs_GLO12.png")
    plot_histograms(gloens, glo12, a.output / filename, glo12_025)


if __name__ == "__main__":
    main()
