#!/usr/bin/env python3
"""Compare endpoint separation boxplots from annual trajectory-diagnostic pickles.

Usage:
 python scripts/compare_system_separation.py --system GLOENS PATH --system GLOW PATH\n python scripts/compare_system_separation.py --system GLOENS PATH --system GLOW PATH --system OTHER PATH
"""
import argparse
import pickle
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

DEFAULT_DAYS = (1, 3, 5, 7, 9, 12, 15, 18, 20, 24, 28)


def load_separation(path, basins=None, reference_day=None):
    with Path(path).open("rb") as stream:
        results = pickle.load(stream)
    if not isinstance(results, (list, tuple)):
        raise ValueError(f"{path}: expected annual list of per-cycle results")
    arrays = []
    for cycle in results:
        if not isinstance(cycle, dict):
            continue
        diagnostics = cycle.get("liu_diagnostics_daily")
        if not isinstance(diagnostics, dict):
            continue
        if "instantaneous_separation_km" not in diagnostics:
            continue
        values = np.asarray(diagnostics["instantaneous_separation_km"], dtype=float)
        if values.ndim == 1:
            values = values[None, :]
        if values.ndim != 2:
            raise ValueError(f"{path}: unexpected separation shape {values.shape}")
        if basins is None:
            arrays.append(values)
            continue
        if reference_day is None:
            if "initial_observed_lon" not in diagnostics or "initial_observed_lat" not in diagnostics:
                raise ValueError(f"{path}: initial coordinates missing; use --region-reference-day 1 explicitly for existing endpoint-only pickles")
            lon = np.atleast_1d(diagnostics["initial_observed_lon"])
            lat = np.atleast_1d(diagnostics["initial_observed_lat"])
        else:
            lon, lat = (np.asarray(diagnostics[k], dtype=float).reshape(values.shape)[:, reference_day - 1]
                        for k in ("observed_lon", "observed_lat"))
        if lon.shape != (values.shape[0],) or lat.shape != lon.shape:
            raise ValueError(f"{path}: coordinate and separation rows differ")
        arrays.append((values, classify(lon, lat, basins)))
    if not arrays:
        raise ValueError(f"{path}: no instantaneous_separation_km diagnostics found")
    return arrays


class GridMasks:
    """Independent Boolean memberships on the published regular one-degree grid."""
    def __init__(self, path):
        import xarray as xr
        self.masks = {}
        with xr.open_dataset(path) as ds:
            for name, da in ds.data_vars.items():
                if set(da.dims) != {"lat", "lon"}:
                    continue
                da = da.transpose("lat", "lon")
                da = da.assign_coords(lon=(da.lon + 180) % 360 - 180).sortby("lon").sortby("lat")
                a = np.asarray(da.values)
                finite = a[np.isfinite(a)]
                if finite.size and np.isin(finite, [0, 1]).all():
                    self.masks[name] = a == 1
                    self.lon = da.lon.values
                    self.lat = da.lat.values
        if not self.masks:
            raise ValueError("No Boolean masks found")
        if not (len(self.lon) == 360 and len(self.lat) == 180
                and np.allclose(np.diff(self.lon), 1)
                and np.allclose(np.diff(self.lat), 1)):
            raise ValueError("Expected regular global one-degree mask grid")

    def classify(self, lon, lat):
        valid = np.isfinite(lon) & np.isfinite(lat) & (np.abs(lat) <= 90)
        x = np.floor((lon[valid] - self.lon[0] + 0.5) % 360).astype(int)
        y = np.floor(lat[valid] - self.lat[0] + 0.5).astype(int).clip(0, 179)
        result = {}
        for name, mask in self.masks.items():
            member = np.zeros(len(lon), dtype=bool)
            member[valid] = mask[y, x]
            result[name] = member
        return result


def draw_dynamical_summary(loaded, output, reference_day):
    """Three lead-time panels, exact 10th/90th percentile whiskers from cached samples."""
    regions = [
        ("boundarycurrents_processes_mask", "Boundary\ncurrents"),
        ("equator_processes_mask", "Equator"),
        ("gyres_processes_mask", "Gyres"),
        ("acc_processes_mask", "ACC"),
        ("remaining_processes_mask", "Remaining"),
    ]
    colors = {"GLOENS": 0, "GLO12_025": 2, "GLONET": 3, "GLONET3": 4}
    by_name = dict(loaded)
    if not set(colors).issubset(by_name):
        raise ValueError("Dynamical summary requires " + ", ".join(colors))
    palette = plt.get_cmap("tab10")
    regional = {key: {name: [a[membership[key]] for a, membership in by_name[name]]
                      for name in colors} for key, _ in regions}
    fig, axes = plt.subplots(1, 3, figsize=(16, 9), sharey=False)
    clipped = []
    for ax, (day, ymax) in zip(axes, [(1, 45), (3, 120), (9, 300)]):
        for i, (key, label) in enumerate(regions):
            stats = {}
            for name in colors:
                values = samples_at(regional[key][name], day)
                if values.size:
                    p10, q1, med, q3, p90 = np.percentile(values, [10, 25, 50, 75, 90])
                    stats[name] = dict(whislo=p10, q1=q1, med=med, q3=q3, whishi=p90, fliers=[])
            best = min((v["med"] for v in stats.values()), default=np.inf)
            for j, (name, index) in enumerate(colors.items()):
                if name not in stats:
                    continue
                st = stats[name]
                color = palette(index)
                ax.bxp([st], positions=[i + (j - 1.5) * 0.19], widths=0.16,
                       showfliers=False, patch_artist=True, manage_ticks=False,
                       boxprops={"facecolor": color, "edgecolor": color, "alpha": 0.55},
                       whiskerprops={"color": color}, capprops={"color": color},
                       medianprops={"color": "black", "linewidth": 4 if st["med"] == best else 1.4})
                if st["whishi"] > ymax:
                    clipped.append(f"D{day} {key} {name}: P90={st['whishi']:.1f} km")
                    ax.plot(i + (j - 1.5) * 0.19, ymax * 0.98, marker="^",
                            color=color, markersize=5, clip_on=False)
        ax.set_title(f"Day {day}", fontsize=20)
        ax.set_xticks(range(len(regions)), [label for _, label in regions], rotation=25, ha="right")
        # Match the geographic regime map, preserving system colors in the boxes.
        for tick, color in zip(ax.get_xticklabels(),
                               ["#d73027", "#e6ab02", "#3288bd", "#7b3294", "#b8d9c2"]):
            tick.set_color(color)
            tick.set_fontweight("bold")
            # A dark outline keeps the lighter map colors readable on white.
            import matplotlib.patheffects as pe
            tick.set_path_effects([pe.withStroke(linewidth=0.65, foreground="#555555")])
        ax.set_xlim(-0.55, len(regions) - 0.45)
        ax.set_ylim(0, ymax)
        ax.tick_params(labelsize=13)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Separation distance (km)", fontsize=17)
    fig.suptitle("Drifter separation by ocean dynamical regime in 2024", fontsize=24, y=0.96)
    from matplotlib.lines import Line2D
    handles = [Patch(facecolor=palette(index), alpha=0.55, label=name)
               for name, index in colors.items()]
    handles.append(Line2D([0], [0], color="black", linewidth=4, label="Lowest median"))
    fig.legend(handles=handles, loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, 0.075), fontsize=15, frameon=False)
    note = "Boxes: P25–P75; whiskers: P10–P90. System-specific valid samples."
    if reference_day:
        note += " Regions assigned using observed day 1."
    if clipped:
        note += " Triangles: P90 exceeds axis limit."
        print("Whiskers above requested limits:\n" + "\n".join(clipped))
    fig.text(0.5, 0.04, note, ha="center", fontsize=11)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.24, wspace=0.23)
    fig.savefig(output, dpi=300)
    plt.close(fig)
    print(f"Saved {output}")


def compare_masks(selected, days, args):
    import csv
    args.regions_file = args.regions_file or args.regions_dir / "ocean_basins_and_dynamical_masks.nc"
    masks = GridMasks(args.regions_file)
    names = list(masks.masks)
    print("Available masks:", ", ".join(names))
    regions = names if args.region.lower() == "all" else [args.region]
    if any(name not in names for name in regions):
        raise ValueError(f"Unknown mask; available: {names}")
    loaded = load_regional_cache(selected, masks, args)
    output = args.output.parent / "dynamical"
    output.mkdir(parents=True, exist_ok=True)
    if args.region.lower() == "all":
        draw_dynamical_summary(loaded, output / "dynamical_summary.png", args.region_reference_day)
    if args.slide_only:
        return
    suffix = "all" if args.region.lower() == "all" else args.region
    with (output / f"separation_mask_counts_{suffix}.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["region", "system", "day", "valid_samples", "mean_km",
                         "median_km", "p25_km", "p75_km", "p90_km"])
        for region in regions:
            systems = [(name, [a[membership[region]] for a, membership in cycles])
                       for name, cycles in loaded]
            counts = draw_comparison(systems, days, output / f"separation_{region}.png",
                                     region + (" (observed day 1)" if args.region_reference_day else ""))
            for (name, day), n in counts.items():
                a = samples_at(dict(systems)[name], day)
                stats = [float(np.mean(a)), *np.percentile(a, [50, 25, 75, 90])] if n else [""] * 5
                writer.writerow([region, name, day, n, *stats])
            print(f"Saved mask comparison: {region}")


def classify(lon, lat, basins):
    if isinstance(basins, GridMasks):
        return basins.classify(lon, lat)
    import geopandas as gpd
    valid = np.isfinite(lon) & np.isfinite(lat) & (np.abs(lat) <= 90)
    labels = np.full(len(lon), "Unassigned", dtype=object)
    points = gpd.GeoDataFrame(geometry=gpd.points_from_xy(
        (lon[valid] + 180) % 360 - 180, lat[valid]), crs="EPSG:4326",
        index=np.flatnonzero(valid))
    joined = gpd.sjoin(points, basins[["region", "geometry"]], how="inner", predicate="intersects")
    for idx, group in joined.groupby(level=0):
        names = group["region"].unique()
        if len(names) == 1:
            labels[idx] = names[0]
    return labels


def plot_regions(basins, output):
    """Plot the actual Marine Regions polygons on an equal-area world map."""
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    fig, ax = plt.subplots(figsize=(15, 9),
                           subplot_kw={"projection": ccrs.EckertIV()})
    ax.set_global()
    ax.set_facecolor("white")
    palette = plt.get_cmap("tab10")
    handles = []
    for i, row in enumerate(basins.sort_values("region").itertuples()):
        color = palette(i % 10)
        ax.add_geometries([row.geometry], crs=ccrs.PlateCarree(),
                          facecolor=color, edgecolor="white",
                          linewidth=0.5, alpha=0.75, zorder=1)
        handles.append(Patch(facecolor=color, alpha=0.75, label=row.region))
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="0.75",
                   edgecolor="none", zorder=2)
    ax.coastlines(resolution="50m", linewidth=0.45, color="0.35", zorder=3)
    ax.set_title("Ocean regions – Marine Regions Global Oceans and Seas (2021)",
                 fontsize=19, pad=12)
    fig.legend(handles=handles, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, 0.045), fontsize=12, frameon=False)
    fig.text(0.5, 0.015, "Source: Marine Regions / VLIZ (2021), doi:10.14284/542",
             ha="center", fontsize=10)
    fig.subplots_adjust(left=0.025, right=0.975, top=0.92, bottom=0.25)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output}")


def samples_at(arrays, day):
    chunks = [a[:, day - 1] for a in arrays if a.shape[1] >= day]
    if not chunks:
        return np.empty(0)
    values = np.concatenate(chunks)
    return values[np.isfinite(values)]


def draw_comparison(systems, days, output, region=None):
    fig, ax = plt.subplots(figsize=(max(12, len(days) * 1.2), 6.5))
    palette = plt.get_cmap("tab10")
    count = len(systems)
    width = min(0.7 / count, 0.34)
    counts = {}
    legend = []
    for index, (label, arrays) in enumerate(systems):
        color = palette(index % 10)
        shift = (index - (count - 1) / 2) * width
        data, positions = [], []
        for i, day in enumerate(days):
            values = samples_at(arrays, day)
            counts[(label, day)] = len(values)
            if values.size:
                data.append(values)
                positions.append(i + shift)
        if not data:
            continue
        box = ax.boxplot(data, positions=positions, widths=width * 0.9,
                         showfliers=False, patch_artist=True, manage_ticks=False,
                         whis=1.5, medianprops={"color": "#202020", "linewidth": 1.4})
        for patch in box["boxes"]:
            patch.set_facecolor(color)
            patch.set_alpha(0.55)
            patch.set_edgecolor(color)
        for part in ("whiskers", "caps"):
            for line in box[part]:
                line.set_color(color)
        legend.append(Patch(facecolor=color, edgecolor=color, alpha=0.55, label=label))
    ax.set_xticks(range(len(days)), [str(d) for d in days])
    ax.set_xlabel("Forecast lead (days)", fontsize=17)
    ax.set_ylabel("Model–observation endpoint separation (km)", fontsize=17)
    ax.set_title("Drifter separation distance: " + " vs ".join(name for name, _ in systems) + ("\n" + region if region else ""),
                 fontsize=20, pad=16)
    ax.tick_params(axis="both", which="major", labelsize=17)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(handles=legend, loc="upper left", fontsize=17)
    fig.text(0.5, 0.01,
             "Boxes: 25th–75th percentile; center: median; whiskers: 1.5×IQR; outliers hidden.",
             ha="center", fontsize=15)
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)
    return counts


def draw_regional_slide(loaded, days, output, reference_day):
    """Three-basin presentation figure; bold median marks the lowest sample median."""
    regions = ("North Atlantic Ocean", "North Pacific Ocean", "Indian Ocean")
    wanted = ("GLOENS", "GLO12_025", "GLONET", "GLONET3")
    systems = [(name, cycles, plt.get_cmap("tab10")(i % 10))
               for i, (name, cycles) in enumerate(loaded) if name in wanted]
    if set(name for name, _, _ in systems) != set(wanted):
        print("Skipping regional slide: requires " + ", ".join(wanted))
        return
    days = [d for d in days if 1 <= d <= 9]
    if not days:
        return
    fig, axes = plt.subplots(1, 3, figsize=(16, 9), sharey=True)
    width = 0.19
    for ax, region in zip(axes, regions):
        regional = [(name, [a[labels == region] for a, labels in cycles], color)
                    for name, cycles, color in systems]
        for k, day in enumerate(days):
            samples = [samples_at(arrays, day) for _, arrays, _ in regional]
            medians = [np.median(a) if a.size else np.inf for a in samples]
            best = min(medians)
            for j, ((name, _, color), values) in enumerate(zip(regional, samples)):
                if not values.size:
                    continue
                winner = medians[j] == best
                ax.boxplot([values], positions=[k + (j - 1.5) * width],
                           widths=width * 0.86, showfliers=False, whis=1.5,
                           patch_artist=True, manage_ticks=False,
                           boxprops={"facecolor": color, "edgecolor": color, "alpha": 0.55},
                           whiskerprops={"color": color}, capprops={"color": color},
                           medianprops={"color": "black", "linewidth": 4 if winner else 1.4})
        ax.set_title(region, fontsize=18, pad=12)
        ax.set_xticks(range(len(days)), [str(d) for d in days])
        ax.set_xlim(-0.55, len(days) - 0.45)
        ax.set_ylim(bottom=0)
        ax.tick_params(labelsize=14)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Separation distance (km)", fontsize=17)
    fig.supxlabel("Forecast lead time (days)", fontsize=17, y=0.19)
    fig.suptitle("Regional drifter separation distance", fontsize=24, y=0.96)
    from matplotlib.lines import Line2D
    handles = [Patch(facecolor=color, edgecolor=color, alpha=0.55, label=name)
               for name, _, color in systems]
    handles.append(Line2D([0], [0], color="black", linewidth=4,
                          label="Lowest median"))
    fig.legend(handles=handles, loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, 0.09), fontsize=15, frameon=False)
    note = "Boxes: IQR; whiskers: 1.5×IQR; outliers hidden. System-specific valid samples."
    if reference_day:
        note += " Regions assigned using observed day 1."
    fig.text(0.5, 0.055, note, ha="center", fontsize=11)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.86, bottom=0.26, wspace=0.12)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)
    plt.close(fig)
    print(f"Saved {output}")


def load_regional_cache(selected, basins, args):
    """Persist per-cycle separation arrays and region labels, independently of plot settings."""
    import hashlib
    import json
    import os
    import tempfile

    def fingerprint(path):
        path = Path(path).resolve()
        stat = path.stat()
        return [str(path), stat.st_size, stat.st_mtime_ns]

    cache_dir = args.cache_dir or args.regions_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    polygon = fingerprint(args.regions_file)
    loaded = []
    for name, path in selected:
        key = {"version": 1, "source": fingerprint(path), "polygon": polygon,
               "name_column": args.region_name_column,
               "reference_day": args.region_reference_day}
        if isinstance(basins, GridMasks):
            key["mask_membership_version"] = 1
        digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:24]
        cache = cache_dir / f"separation_{digest}.pkl"
        if cache.exists() and not args.rebuild_cache:
            print(f"{name}: loading regional cache {cache}", flush=True)
            with cache.open("rb") as stream:
                cycles = pickle.load(stream)
        else:
            if args.plot_only:
                raise FileNotFoundError(f"No current cache for {name}: {cache}. Run without --plot-only first.")
            print(f"{name}: building regional cache", flush=True)
            cycles = load_separation(path, basins, args.region_reference_day)
            if fingerprint(path) != key["source"] or fingerprint(args.regions_file) != polygon:
                raise RuntimeError("Input changed while building cache; rerun.")
            tmp = None
            try:
                with tempfile.NamedTemporaryFile(dir=cache_dir, delete=False) as stream:
                    tmp = Path(stream.name)
                    pickle.dump(cycles, stream, protocol=pickle.HIGHEST_PROTOCOL)
                os.replace(tmp, cache)
            finally:
                if tmp is not None:
                    tmp.unlink(missing_ok=True)
            print(f"{name}: saved regional cache {cache}", flush=True)
        loaded.append((name, cycles))
    return loaded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", nargs=2, action="append", metavar=("NAME", "PICKLE"),
                        help="System name and annual pickle; repeat for each system")
    parser.add_argument("--gloens-pickle", type=Path, help="Legacy GLOENS pickle option")
    parser.add_argument("--glow-pickle", type=Path, help="Legacy GLOW pickle option")
    parser.add_argument("--output", type=Path,
                        default=Path("imgs/AdvectionRK4/system_separation_boxplots.png"))
    parser.add_argument("--days", type=int, nargs="+", default=DEFAULT_DAYS)
    parser.add_argument("--regions-file", type=Path, help="Marine Regions GOaS v1 GeoPackage or shapefile")
    parser.add_argument("--regions-dir", type=Path, default=Path("/scratch/cregnier/WORK_lagrangian/REGIONS"))
    parser.add_argument("--region-name-column", help="Override polygon name field")
    parser.add_argument("--region", default="Global", help="Exact polygon name or all")
    parser.add_argument("--region-reference-day", type=int, choices=[1],
                        help="Explicitly classify by observed day-1 endpoint for older pickles")
    parser.add_argument("--cache-dir", type=Path, help="Regional intermediate cache directory")
    cache_mode = parser.add_mutually_exclusive_group()
    cache_mode.add_argument("--rebuild-cache", action="store_true")
    cache_mode.add_argument("--plot-only", action="store_true", help="Require existing regional caches")
    parser.add_argument("--slide-only", action="store_true", help="Only generate the three-basin presentation figure")
    parser.add_argument("--region-type", choices=["basin", "dynamical"], default="basin")
    args = parser.parse_args()
    if args.slide_only and args.region.lower() != "all":
        parser.error("--slide-only requires --region all")
    if args.region == "Global" and (args.plot_only or args.rebuild_cache):
        parser.error("Regional cache options require --region all or a named region")
    selected = list(args.system or [])
    if args.gloens_pickle:
        selected.append(("GLOENS", str(args.gloens_pickle)))
    if args.glow_pickle:
        selected.append(("GLOW", str(args.glow_pickle)))
    if len(selected) < 2:
        parser.error("Provide at least two systems using --system NAME PICKLE")
    names = [name for name, _ in selected]
    if len(names) != len(set(names)):
        parser.error("System names must be unique")
    days = sorted(set(args.days))
    if any(d < 1 for d in days):
        parser.error("Lead days must be positive")
    if args.region_type == "dynamical":
        compare_masks(selected, days, args)
        return
    if args.region != "Global":
        if not args.regions_file:
            candidates = sorted(args.regions_dir.rglob("*.gpkg"))
            if not candidates:
                import zipfile
                archive = args.regions_dir / "GOaS_v1_20211214_gpkg.zip"
                if archive.is_file():
                    with zipfile.ZipFile(archive) as z:
                        for member in z.infolist():
                            if member.filename.lower().endswith(".gpkg"):
                                target = args.regions_dir / Path(member.filename).name
                                with z.open(member) as src, target.open("wb") as dst:
                                    import shutil
                                    shutil.copyfileobj(src, dst)
                    candidates = sorted(args.regions_dir.rglob("*.gpkg"))
            if len(candidates) != 1:
                parser.error(f"Expected one GeoPackage in {args.regions_dir}; found {candidates}. Use --regions-file.")
            args.regions_file = candidates[0]
        print(f"Using region polygons: {args.regions_file}")
        import geopandas as gpd
        basins = gpd.read_file(args.regions_file).to_crs("EPSG:4326")
        name_column = args.region_name_column or next((c for key in ("name", "geoname", "region", "ocean", "sea_name") for c in basins.columns if c.lower() == key), None)
        if name_column not in basins.columns:
            raise ValueError(f"No name field in polygon dataset: {list(basins.columns)}")
        basins = basins.rename(columns={name_column: "region"})[["region", "geometry"]]
        basins = basins.dissolve(by="region", as_index=False)
        if not args.slide_only:
            plot_regions(basins, args.output.parent / "ocean_regions_eckert4.png")
        names = sorted(basins.region.unique())
        regions = ["Global", *names] if args.region.lower() == "all" else [args.region]
        if any(region not in ["Global", *names] for region in regions):
            parser.error(f"Available regions: {names}")
        loaded = load_regional_cache(selected, basins, args)
        if args.region.lower() == "all":
            draw_regional_slide(loaded, days,
                                args.output.parent / "regional_separation_slide.png",
                                args.region_reference_day)
        if args.slide_only:
            return
        import csv
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.with_name(args.output.stem + "_regional_counts.csv").open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(["region", "system", "day", "valid_samples", "mean_km", "median_km", "p25_km", "p75_km", "p90_km"])
            for name, cycles in loaded:
                print(name, "unassigned:", sum(np.count_nonzero(labels == "Unassigned") for _, labels in cycles))
            for region in regions:
                systems = [(name, [a if region == "Global" else a[labels == region]
                                   for a, labels in cycles]) for name, cycles in loaded]
                slug = re.sub(r"[^a-zA-Z0-9]+", "_", region).strip("_")
                output = args.output.with_name(args.output.stem + "_" + slug + args.output.suffix)
                title = region + (" (observed day 1)" if args.region_reference_day and region != "Global" else "")
                counts = draw_comparison(systems, days, output, title)
                for (name, day), n in counts.items():
                    a = samples_at(dict(systems)[name], day)
                    stats = [float(np.mean(a)), *np.percentile(a, [50, 25, 75, 90])] if n else [""] * 5
                    writer.writerow([region, name, day, n, *stats])
                print(f"Saved {output}")
        return
    systems = [(name, load_separation(path)) for name, path in selected]
    counts = draw_comparison(systems, days, args.output)
    print(f"Saved {args.output}")
    for day in days:
        print(f"Day {day:2d}: " + "; ".join(
            f"{name} n={counts.get((name, day), 0):6d}" for name, _ in systems))


if __name__ == "__main__":
    main()
