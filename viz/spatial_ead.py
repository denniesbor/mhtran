# viz/spatial_ead.py
# Role: map conditional asset damage without annualizing scenario inputs
# Author: Dennies Bor
# Description: reads classified asset results and writes spatial_damage.
#              Each panel states its probability or scenario basis.

from __future__ import annotations

import string
import sys
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import geopandas as gpd
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from configs import FIGURE_DIR
from configs import FULL_WIDTH
from configs import HOTSPOTS_DIR
from configs import WGS84
from configs import apply_style
from configs import get_logger
from configs import figure_legend
from configs import panel_label
from configs import save_figure
from utils import HAZARD_REGISTRY
from utils import get_hazard_contract
from utils import load_lines
from utils import load_subs

log = get_logger("viz_spatial_edd")

PROJ      = ccrs.LambertConformal(central_longitude=-97, central_latitude=38)
PC        = ccrs.PlateCarree()
EXTENT    = [-125, -66, 24, 50]

HAZARDS = tuple(
    hazard for hazard in HAZARD_REGISTRY if hazard != "geomag_250yr"
)


def _hazard_title(hazard: str) -> str:
    contract = get_hazard_contract(hazard)
    return contract.display_name

CMAP   = plt.cm.viridis
HV_KV  = 345.0
LABELS = list(string.ascii_lowercase)


def _hv_filter(subs: gpd.GeoDataFrame, lines: gpd.GeoDataFrame):
    hv_lines = lines[lines["V"] >= HV_KV].copy()
    valid    = set(hv_lines["name"].astype(str))
    hv_subs  = subs[
        subs["connected_tl_id"].apply(
            lambda x: any(
                str(v) in valid
                for v in (x if hasattr(x, "__iter__") and not isinstance(x, str) else [x])
            )
        )
    ].copy()
    return hv_subs.to_crs(WGS84), hv_lines.to_crs(WGS84)


def _global_norm(
    subs_edr: gpd.GeoDataFrame,
    lines_edr: gpd.GeoDataFrame,
    hazards: list[str],
) -> mcolors.LogNorm:
    cols_s = [
        f"damage_{hazard}_usd"
        for hazard in hazards
        if f"damage_{hazard}_usd" in subs_edr.columns
    ]
    cols_l = [
        f"damage_{hazard}_usd"
        for hazard in hazards
        if f"damage_{hazard}_usd" in lines_edr.columns
    ]
    vals = np.concatenate([
        subs_edr[cols_s].values.ravel() if cols_s else np.array([]),
        lines_edr[cols_l].values.ravel() if cols_l else np.array([]),
    ])
    vals = vals[np.isfinite(vals) & (vals > 1.0)]
    vmin = 1.0
    vmax = np.percentile(vals, 99) if len(vals) else 1e5
    log.info("global conditional damage colorscale: $%.2f to $%.2f", vmin, vmax)
    return mcolors.LogNorm(vmin=vmin, vmax=vmax)


def _draw_panel(
    ax,
    h: str,
    title: str,
    label: str,
    subs_edr: gpd.GeoDataFrame,
    lines_edr: gpd.GeoDataFrame,
    hv_geoms,
    hv_subs: gpd.GeoDataFrame,
    norm: mcolors.LogNorm,
) -> None:
    ax.set_extent(EXTENT, crs=PC)
    ax.add_feature(cfeature.LAND,      facecolor="#f5f5f5", zorder=0)
    ax.add_feature(cfeature.OCEAN,     facecolor="#e6f2ff", zorder=0)
    ax.add_feature(cfeature.LAKES,     facecolor="#e6f2ff", zorder=0)
    ax.add_feature(cfeature.STATES,    edgecolor="gray",    linewidth=0.2, zorder=1)
    ax.add_feature(cfeature.BORDERS,   edgecolor="black",   linewidth=0.4, zorder=1)
    ax.add_feature(cfeature.COASTLINE, edgecolor="black",   linewidth=0.3, zorder=1)

    ax.add_collection(LineCollection(
        [list(g.coords) for g in hv_geoms if g is not None],
        linewidths=0.3, colors="gray", alpha=0.15, transform=PC, zorder=2, rasterized=True,
    ))
    ax.scatter(
        hv_subs.geometry.x, hv_subs.geometry.y,
        s=1.0, c="gray", alpha=0.15, linewidths=0, transform=PC, zorder=2, rasterized=True,
    )

    col = f"damage_{h}_usd"

    if col in lines_edr.columns:
        l_sub = lines_edr[[col, "geometry"]].dropna(subset=[col])
        l_sub = l_sub[l_sub[col] > 0]
        if len(l_sub):
            segs = [list(g.coords) for g in l_sub.geometry if g is not None]
            lc = LineCollection(segs, cmap=CMAP, norm=norm,
                                linewidths=0.5, alpha=0.7, transform=PC, zorder=3, rasterized=True)
            lc.set_array(l_sub[col].values)
            ax.add_collection(lc)

    if col in subs_edr.columns:
        s_sub = subs_edr[[col, "geometry"]].dropna(subset=[col])
        s_sub = s_sub[s_sub[col] > 0]
        if len(s_sub):
            ax.scatter(
                s_sub.geometry.x, s_sub.geometry.y,
                c=s_sub[col].values, s=3,
                cmap=CMAP, norm=norm,
                marker="s", edgecolors="none",
                alpha=0.85, transform=PC, zorder=4, rasterized=True,    
            )

    panel_label(ax, f"({label}) {title}")


def _add_colorbar(fig, norm: mcolors.LogNorm) -> None:
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=norm)
    sm.set_array([])
    height = fig.get_figheight()
    cax = fig.add_axes([0.06, 0.58 / height, 0.50, 0.10 / height])
    cb  = fig.colorbar(sm, cax=cax, orientation="horizontal", extend="both")
    ticks = [(1, "$1"), (100, "$100"), (10_000, "$10K"),
             (1_000_000, "$1M"), (100_000_000, "$100M")]
    ticks = [(value, label) for value, label in ticks if norm.vmin <= value <= norm.vmax]
    cb.set_ticks([value for value, _ in ticks])
    cb.set_ticklabels([label for _, label in ticks])
    cb.set_label("Conditional damage per asset [USD]")
    cb.ax.tick_params(labelsize=10)
    cb.ax.minorticks_off()
    cb.outline.set_visible(False)


def _damage_legend(fig) -> None:
    handles = [
        Line2D([], [], marker="s", ls="None", color="gray", markersize=4, label="Substations"),
        Line2D([], [], color="gray", linewidth=1, label="Transmission lines"),
    ]
    legend = figure_legend(fig, handles, ncol=1)
    legend.set_loc("center")
    legend.set_bbox_to_anchor((0.79, 0.37 / fig.get_figheight()))
    legend.set_title("Asset type", prop={"size": 10})


def _damage_axes():
    fig, axes = plt.subplots(
        5, 2, figsize=(FULL_WIDTH, 11.2), facecolor="white",
        subplot_kw={"projection": PROJ},
    )
    active = list(axes.flat)
    for index, ax in enumerate(active):
        ax.set_extent(EXTENT, crs=PC)
        ax.set_aspect("equal", adjustable="box")
        ax.set_anchor("E" if index % 2 == 0 else "W")
    fig.subplots_adjust(left=0.03, right=0.98, top=1 - 0.35 / 11.2, bottom=0.8 / 11.2,
                        wspace=0.06, hspace=0.14)
    return fig, active


def main(*, model_dir: Path | None = None, output_dir: Path | None = None) -> int:
    model_dir = HOTSPOTS_DIR if model_dir is None else Path(model_dir)
    figure_dir = FIGURE_DIR if output_dir is None else Path(output_dir)
    apply_style()

    for name in ("subs_edr.parquet", "lines_edr.parquet"):
        if not (model_dir / name).exists():
            raise FileNotFoundError(f"{name} missing -- run scripts/fragility.py first")

    subs_edr  = gpd.read_parquet(model_dir / "subs_edr.parquet").to_crs(WGS84)
    lines_edr = gpd.read_parquet(model_dir / "lines_edr.parquet").to_crs(WGS84)

    hv_subs, hv_lines = _hv_filter(load_subs(), load_lines())
    hv_geoms = hv_lines.geometry.dropna()

    hazards = list(HAZARDS)
    norm = _global_norm(subs_edr, lines_edr, hazards)

    fig, axes = _damage_axes()

    for idx, hazard in enumerate(HAZARDS):
        _draw_panel(
            axes[idx],
            hazard,
            _hazard_title(hazard),
            LABELS[idx],
            subs_edr, lines_edr, hv_geoms, hv_subs, norm,
        )
        log.info("panel (%s) %s rendered", LABELS[idx], hazard)
    _add_colorbar(fig, norm)
    _damage_legend(fig)

    pdf_out, png_out = save_figure(fig, figure_dir / "spatial_damage")
    log.info("wrote %s, %s", pdf_out.name, png_out.name)

    return 0


if __name__ == "__main__":
    sys.exit(main())
