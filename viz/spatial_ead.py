# viz/spatial_ead.py
# Role: single 5x2 figure of expected daily damage per asset across all hazards
# Author: Dennies Bor
# Description: reads data/hotspots/{subs,lines}_edr.parquet and writes one
#              spatial_ead.{pdf,png} sized for an A4-style page.

from __future__ import annotations

import string
import sys

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import geopandas as gpd
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from configs import FIGURE_DIR, HOTSPOTS_DIR, WGS84, apply_style, get_logger
from utils import load_lines, load_subs

log = get_logger("viz_spatial_ead")

PROJ      = ccrs.LambertConformal(central_longitude=-97, central_latitude=38)
PC        = ccrs.PlateCarree()
EXTENT    = [-123, -66, 22, 50]

HAZARDS = {
    "earthquake": "Earthquake \n(475-yr RP)",
    "flood":      "Flood \n(100-yr RP)",
    "landslide":  "Landslide \n(USGS susceptibility)",
    "wildfire":   "Wildfire \n(WHP index)",
    "wind":       "Wind \n(100-yr RP)",
    "hail":       "Hail \n(p95, in)",
    "tornado":    "Tornado \n(EF2+/yr, 1996-2024)",
    "fzg":        "Freezing rain + wind gust \n(50-yr RP)",
    "lightning":  "Lightning \n(annual flash rate)",
    "geomag":     "Geomagnetic \n(100-yr RP)",
}

CMAP   = plt.cm.plasma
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
    cols_s = [f"ead_{h}" for h in hazards if f"ead_{h}" in subs_edr.columns]
    cols_l = [f"ead_{h}" for h in hazards if f"ead_{h}" in lines_edr.columns]
    vals = np.concatenate([
        subs_edr[cols_s].values.ravel() if cols_s else np.array([]),
        lines_edr[cols_l].values.ravel() if cols_l else np.array([]),
    ])
    vals = vals[np.isfinite(vals) & (vals > 1.0)]
    vmin = 1.0
    vmax = np.percentile(vals, 99) if len(vals) else 1e5
    log.info("global EAD colorscale: $%.2f -- $%.2f /day", vmin, vmax)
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

    col = f"ead_{h}"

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

    ax.text(0.52, 0.03, f"({label}) {title}",
            fontsize=8.5, transform=ax.transAxes, ha="left", va="bottom")


def _add_colorbar(fig, norm: mcolors.LogNorm) -> None:
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=norm)
    sm.set_array([])
    cax = fig.add_axes([0.20, 0.025, 0.6, 0.008])
    cb  = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([1, 10, 100, 1_000, 10_000, 100_000])
    cb.set_ticklabels(["$1", "$10", "$100", "$1K", "$10K", "$100K"])
    cb.ax.set_title("Expected daily damage per asset ($/day)", fontsize=9, pad=3)
    cb.ax.tick_params(labelsize=7.5)
    cb.outline.set_visible(False)


def main() -> int:
    apply_style()

    for name in ("subs_edr.parquet", "lines_edr.parquet"):
        if not (HOTSPOTS_DIR / name).exists():
            raise FileNotFoundError(f"{name} missing -- run scripts/fragility.py first")

    subs_edr  = gpd.read_parquet(HOTSPOTS_DIR / "subs_edr.parquet").to_crs(WGS84)
    lines_edr = gpd.read_parquet(HOTSPOTS_DIR / "lines_edr.parquet").to_crs(WGS84)

    hv_subs, hv_lines = _hv_filter(load_subs(), load_lines())
    hv_geoms = hv_lines.geometry.dropna()

    hazards = list(HAZARDS)
    norm = _global_norm(subs_edr, lines_edr, hazards)

    fig, axes = plt.subplots(
        5, 2, figsize=(7.5, 11.8), facecolor="white",
        subplot_kw={"projection": PROJ},
    )
    plt.subplots_adjust(
        left=0.03, right=0.98,
        top=0.98, bottom=0.06,
        wspace=0.04, hspace=0.05,
    )

    for idx, (h, title) in enumerate(HAZARDS.items()):
        _draw_panel(
            axes.flat[idx], h, title, LABELS[idx],
            subs_edr, lines_edr, hv_geoms, hv_subs, norm,
        )
        log.info("panel (%s) %s rendered", LABELS[idx], h)
        
    for ax in axes.flat:
        ax.set_aspect("auto")

    _add_colorbar(fig, norm)

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    pdf_out = FIGURE_DIR / "spatial_ead.pdf"
    png_out = FIGURE_DIR / "spatial_ead.png"
    fig.savefig(pdf_out, bbox_inches="tight", facecolor="white")
    fig.savefig(png_out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info("wrote %s, %s", pdf_out.name, png_out.name)

    return 0


if __name__ == "__main__":
    sys.exit(main())