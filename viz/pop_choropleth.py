# viz/pop_choropleth.py
# Role: population allocated to affected substation sites by hazard
# Author: Dennies Bor
# Description: draws saved population allocations at their actual site locations
#              in shared discrete classes. Coincident affected assets are combined
#              after probability weighting. Allocation geometry is not redrawn.

from __future__ import annotations

import string
import sys
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from configs import FIGURE_DIR
from configs import HOTSPOTS_DIR
from configs import TILES_DIR
from configs import WGS84
from configs import apply_style
from configs import get_logger
from configs import FULL_WIDTH
from configs import figure_legend
from configs import panel_label
from configs import save_figure
from scripts.econ import load_substation_economics
from scripts.econ import load_population_allocation
from utils import get_hazard_contract
from utils import load_lines
from utils import load_subs

log = get_logger("viz_pop_choropleth")

PROJ   = ccrs.LambertConformal(central_longitude=-97, central_latitude=38)
PC     = ccrs.PlateCarree()
EXTENT = [-125, -66, 24, 50]

ACTIVE = ("earthquake", "flood", "landslide", "tornado", "geomag", "fzg")

PANEL_LABELS = list(string.ascii_lowercase)

POPULATION_BREAKS = np.array([1e3, 1e4, 1e5, 1e6])
POPULATION_LABELS = ("<1K", "1K to <10K", "10K to <100K", "100K to <1M", "1M or more")
POPULATION_COLORS = ("#482878", "#31688E", "#1F9E89", "#6DCD59", "#B8DE29")
HV_KV = 345.0


def _hv_background(subs: gpd.GeoDataFrame, lines: gpd.GeoDataFrame):
    hv_lines = lines[lines["V"] >= HV_KV].to_crs(WGS84)
    valid = set(hv_lines["name"].astype(str))
    hv_subs = subs[
        subs["connected_tl_id"].apply(
            lambda x: any(str(v) in valid for v in (x if hasattr(x, "__iter__") and not isinstance(x, str) else [x]))
        )
    ].to_crs(WGS84)
    return hv_subs, hv_lines


def _affected_population(
    polygons: gpd.GeoDataFrame, affected: pd.DataFrame, *, weighted: bool,
) -> tuple[gpd.GeoDataFrame, float, int]:
    affected = affected.copy()
    affected["SS_ID"] = affected["SS_ID"].astype(str)
    if affected["SS_ID"].duplicated().any():
        raise ValueError("affected population map requires unique asset IDs")
    missing_ids = set(affected["SS_ID"]) - set(polygons["sub_id"])
    if missing_ids:
        raise ValueError(f"population map is missing affected assets: {sorted(missing_ids)}")
    selected = polygons[polygons["sub_id"].isin(affected["SS_ID"])].copy()
    selected["_pop_weight"] = selected["POP20"]
    if weighted:
        if "mean_failure_prob" not in affected:
            raise ValueError("geomagnetic population requires failure probabilities")
        probabilities = selected["sub_id"].map(affected.set_index("SS_ID")["mean_failure_prob"])
        if probabilities.isna().any() or not np.isfinite(probabilities).all() or not probabilities.between(0, 1).all():
            raise ValueError("geomagnetic population requires finite failure probabilities in [0, 1]")
        selected["_pop_weight"] *= probabilities
    missing = int(selected["_pop_weight"].isna().sum())
    total = float(selected["_pop_weight"].sum())
    if "site_id" in selected:
        totals = selected.groupby("site_id")["_pop_weight"].agg(lambda values: values.sum(min_count=len(values)))
        selected = selected.drop_duplicates("site_id").copy()
        selected["_pop_weight"] = selected["site_id"].map(totals)
    return selected, total, missing


def _population_sites(path: Path) -> gpd.GeoDataFrame:
    allocation = load_population_allocation(path, allow_incomplete=True)
    if allocation.geometry.isna().any() or not allocation.geom_type.eq("Point").all():
        raise ValueError(f"{path}: population display requires the saved substation points")
    return allocation.to_crs(WGS84)


def _draw_population_points(ax, selected: gpd.GeoDataFrame) -> None:
    values = selected["_pop_weight"]
    if np.isinf(values).any() or values.lt(0).any():
        raise ValueError("population display requires nonnegative finite values or explicit unknowns")
    positive = selected.loc[values.gt(0)].sort_values("_pop_weight")
    if not positive.empty:
        classes = np.searchsorted(POPULATION_BREAKS, positive["_pop_weight"], side="right")
        ax.scatter(
            positive.geometry.x, positive.geometry.y,
            c=[POPULATION_COLORS[index] for index in classes], s=12,
            edgecolors="black", linewidths=0.15, transform=PC, zorder=4, rasterized=True,
        )
    for mask, marker, color in ((values.eq(0), "o", "gray"), (values.isna(), "x", "black")):
        points = selected.loc[mask]
        if not points.empty:
            options = {"facecolors": "none", "edgecolors": color} if marker == "o" else {"c": color}
            ax.scatter(points.geometry.x, points.geometry.y, marker=marker, s=12,
                       linewidths=0.6, transform=PC, zorder=5, rasterized=True, **options)


def _population_legend(fig) -> None:
    handles = [Line2D([], [], marker="o", ls="None", markerfacecolor=color,
                      markeredgecolor="black", markeredgewidth=0.3, markersize=4, label=label)
               for color, label in zip(POPULATION_COLORS, POPULATION_LABELS)]
    handles.extend([
        Line2D([], [], marker="o", ls="None", markerfacecolor="none",
               markeredgecolor="gray", markersize=4, label="Zero"),
        Line2D([], [], marker="x", ls="None", color="black", markersize=4, label="Unknown"),
    ])
    legend = figure_legend(fig, handles, ncol=4)
    legend.set_title("Allocated population per site [people]", prop={"size": 10})


def _draw_panel(ax, h: str, idx: int, sub_econ: gpd.GeoDataFrame,
                hv_subs: gpd.GeoDataFrame, hv_geoms, model_dir: Path) -> dict[str, object]:
    ax.set_extent(EXTENT, crs=PC)
    ax.set_aspect("equal", adjustable="box")
    ax.set_rasterization_zorder(5.5)

    ax.add_feature(cfeature.LAND,      facecolor="#f5f5f5", zorder=0)
    ax.add_feature(cfeature.OCEAN,     facecolor="#e6f2ff", zorder=0)
    ax.add_feature(cfeature.LAKES,     facecolor="#e6f2ff", zorder=0)
    ax.add_feature(cfeature.STATES,    edgecolor="gray",    linewidth=0.2,  zorder=1)
    ax.add_feature(cfeature.BORDERS,   edgecolor="black",   linewidth=0.4,  zorder=1)
    ax.add_feature(cfeature.COASTLINE, edgecolor="black",   linewidth=0.3,  zorder=1)

    contract = get_hazard_contract(h)
    aff_path = (
        model_dir / f"affected_subs_{contract.affected_stem}.parquet"
    )
    if not aff_path.exists():
        raise FileNotFoundError(aff_path)
    else:
        affected      = gpd.read_parquet(aff_path)
        affected_ids = affected["SS_ID"].astype(str).unique()
        affected_sites, pop_total, missing = _affected_population(
            sub_econ, affected, weighted=h.startswith("geomag"),
        )

    ax.add_collection(LineCollection(
        [list(g.coords) for g in hv_geoms if g is not None],
        linewidths=0.3, colors="gray", alpha=0.15, transform=PC, zorder=3, rasterized=True,
    ))
    ax.scatter(
        hv_subs.geometry.x, hv_subs.geometry.y,
        s=1.5, c="gray", alpha=0.15, linewidths=0, transform=PC, zorder=3, rasterized=True,
    )
    _draw_population_points(ax, affected_sites)

    panel_label(ax, f"({PANEL_LABELS[idx]}) {contract.display_name}")
    return {"hazard": h, "affected_substations": len(affected_ids),
            "covered_population_people": pop_total, "unknown_population_assets": missing}


def _population_axes():
    fig, axes = plt.subplots(
        3, 2, figsize=(FULL_WIDTH, 7.8),
        subplot_kw={"projection": PROJ}, facecolor="white",
    )
    fig.subplots_adjust(
        left=0.03, right=0.98, top=1 - 0.35 / 7.8, bottom=0.95 / 7.8,
        wspace=0.06, hspace=0.14,
    )
    for ax in axes.flat:
        ax.set_extent(EXTENT, crs=PC)
        ax.set_aspect("equal", adjustable="box")
    return fig, list(axes.flat)


def main(
    *, model_dir: Path | None = None, output_dir: Path | None = None,
    population_file: Path | None = None,
) -> int:
    model_dir = HOTSPOTS_DIR if model_dir is None else Path(model_dir)
    figure_dir = FIGURE_DIR if output_dir is None else Path(output_dir)
    apply_style()
    if population_file is not None:
        sub_econ = _population_sites(Path(population_file))
    else:
        if not TILES_DIR.exists():
            raise FileNotFoundError(f"{TILES_DIR} missing")
        allocated = load_substation_economics(TILES_DIR).drop(columns="geometry")
        locations = load_subs()[["SS_ID", "geometry"]].rename(columns={"SS_ID": "sub_id"})
        locations["sub_id"] = locations["sub_id"].astype(str)
        allocated["sub_id"] = allocated["sub_id"].astype(str)
        merged = allocated.merge(locations, on="sub_id", how="left", validate="one_to_one")
        if merged["geometry"].isna().any():
            raise ValueError("population display is missing authoritative substation locations")
        sub_econ = gpd.GeoDataFrame(merged, geometry="geometry", crs=locations.crs).to_crs(WGS84)
    hv_subs, hv_lines = _hv_background(load_subs(), load_lines())
    hv_geoms = hv_lines.geometry.dropna()

    fig, axes = _population_axes()

    summaries = []
    for idx, h in enumerate(ACTIVE):
        summaries.append(_draw_panel(axes[idx], h, idx, sub_econ, hv_subs, hv_geoms, model_dir))
        log.info("panel (%s) %s rendered", PANEL_LABELS[idx], h)

    _population_legend(fig)
    pdf_out, png_out = save_figure(fig, figure_dir / "pop_choropleth")
    summary = pd.DataFrame(summaries)
    if "allocation_method" in sub_econ:
        methods = sub_econ["allocation_method"].dropna().unique()
        if len(methods) != 1:
            raise ValueError("population map requires one allocation method")
        summary["allocation_method"] = methods[0]
    summary.to_csv(figure_dir / "pop_choropleth.csv", index=False)

    log.info("wrote %s, %s", pdf_out.name, png_out.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
