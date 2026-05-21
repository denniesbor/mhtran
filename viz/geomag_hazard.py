# viz/hazard_geomag.py
# Role: geoelectric field hazard and substation failure-probability maps.
# Author: Dennies Bor

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import geopandas as gpd
import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from configs import FIGURE_DIR, HOTSPOTS_DIR, WGS84, apply_style, get_logger
from utils import load_efield_grid, load_lines, load_subs

log = get_logger("viz_hazard_geomag")

PROJ   = ccrs.LambertConformal(central_longitude=-97, central_latitude=38)
PC     = ccrs.PlateCarree()
EXTENT = [-120, -75, 25, 50]

from configs import DATA_DIR
NERC_SHP = DATA_DIR / "c-swim" / "nerc" / "electricity_operators.shp"

EFIELD_CMAP = "YlOrRd"
EFIELD_VMIN = 0.01

VOLT_LEVELS = [161, 230, 345, 500, 765]
VOLT_COLORS = ["purple", "blue", "green", "orange", "maroon"]
VOLT_WIDTHS = [0.20, 0.30, 0.40, 0.50, 0.60]

P_BINS   = [0, 10, 20, 40, 50, 75, 101]
P_LABELS = ["<10%", "10–20%", "20–40%", "40–50%", "50–75%", ">75%"]
_YRAMP   = plt.cm.get_cmap("YlOrRd", 5)
P_COLORS = ["#9ca3af"] + [_YRAMP(i) for i in range(5)]
P_SIZES  = [5, 50, 65, 120, 160, 210]

RPS    = [100, 250]
LABELS = {100: "(a) 100-yr RP", 250: "(b) 250-yr RP"}


def _trimmed_cmap(name="YlOrRd", cut_low=0.05):
    base = plt.cm.get_cmap(name)
    colors = base(np.linspace(cut_low, 1.0, 256))
    return mcolors.LinearSegmentedColormap.from_list(f"{name}_trim", colors)


@lru_cache(maxsize=1)
def _conus_geom():
    from cartopy.io.shapereader import natural_earth, Reader
    from shapely.geometry import box
    shp = natural_earth(resolution="50m", category="cultural", name="admin_0_countries")
    us = next(
        (r.geometry for r in Reader(shp).records()
         if r.attributes.get("ADMIN") == "United States of America"),
        None,
    )
    if us is None:
        return None
    return us.intersection(box(-125.0, 24.0, -66.5, 50.0))


def _conus_mask(LON, LAT):
    import shapely.vectorized
    geom = _conus_geom()
    if geom is None or geom.is_empty:
        return np.ones_like(LON, dtype=bool)
    return shapely.vectorized.contains(geom, LON, LAT)


def _add_nerc_regions(ax):
    if not NERC_SHP.exists():
        return
    try:
        nerc = gpd.read_file(NERC_SHP)
        for geom in nerc.geometry:
            ax.add_geometries(
                [geom], crs=PC,
                edgecolor="dimgray", facecolor="none",
                linewidth=0.7, alpha=0.8, zorder=3,
            )
    except Exception as e:
        log.warning("NERC regions skipped: %s", e)


def _setup_map(ax):
    ax.set_extent(EXTENT, crs=PC)
    ax.add_feature(cfeature.LAND,      facecolor="#F0F0F0", zorder=0)
    ax.add_feature(cfeature.OCEAN,     facecolor="#d0e8f5", zorder=0)
    ax.add_feature(cfeature.LAKES,     facecolor="#d0e8f5", zorder=0)
    ax.add_feature(cfeature.STATES,    edgecolor="darkgrey", linewidth=0.3, zorder=1)
    ax.add_feature(cfeature.BORDERS,   edgecolor="black",    linewidth=0.5, zorder=1)
    ax.add_feature(cfeature.COASTLINE, edgecolor="black",    linewidth=0.4, zorder=1)
    ax.gridlines(draw_labels=False, linewidth=0.4, alpha=0.4, zorder=1)


def _draw_efield(ax, LON, LAT, E_grid, norm, cmap, alpha=0.75):
    mask = _conus_mask(LON, LAT)
    E_plot = np.where(np.isfinite(E_grid) & mask, E_grid, np.nan)
    return ax.pcolormesh(
        LON, LAT, E_plot,
        cmap=cmap, norm=norm,
        shading="gouraud", alpha=alpha,
        transform=PC, zorder=2,
    )


def _draw_lines(ax, lines):
    lines_4326 = lines.to_crs(WGS84)
    for v, col, lw in zip(VOLT_LEVELS, VOLT_COLORS, VOLT_WIDTHS):
        seg = lines_4326[lines_4326["V"] == v]
        if seg.empty:
            continue
        ax.add_collection(LineCollection(
            [np.array(g.coords) for g in seg.geometry if g is not None],
            linewidths=lw, colors=col, alpha=0.45,
            transform=PC, zorder=4,
        ))


def _draw_pfail_scatter(ax, aff):
    if aff is None or len(aff) == 0:
        return
    aff4 = aff.to_crs(WGS84).copy()
    aff4["p_pct"] = aff4["mean_failure_prob"] * 100.0
    aff4["bin"] = pd.cut(
        aff4["p_pct"], bins=P_BINS, labels=P_LABELS,
        include_lowest=True, right=False,
    )
    aff4.loc[aff4["p_pct"] >= 75, "bin"] = ">75%"
    for lbl, col, sz in zip(P_LABELS, P_COLORS, P_SIZES):
        sel = aff4[aff4["bin"] == lbl]
        if sel.empty:
            continue
        ax.scatter(
            sel.geometry.x, sel.geometry.y,
            s=sz, facecolors=col, edgecolors="black",
            linewidths=0.3, alpha=0.9,
            transform=PC, zorder=5,
        )


def _shared_norm(grids):
    gmax = max(
        float(np.nanmax(E)) for _, _, E in grids.values() if np.isfinite(E).any()
    )
    vmax = int(np.ceil(gmax))
    linthresh = max(0.03 * vmax, 1e-6)
    norm = mcolors.SymLogNorm(
        linthresh=linthresh, linscale=0.1,
        vmin=EFIELD_VMIN, vmax=vmax,
    )
    return norm, vmax


def _save(fig, name):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    pdf = FIGURE_DIR / f"{name}.pdf"
    png = FIGURE_DIR / f"{name}.png"
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info("wrote %s, %s", pdf.name, png.name)


def make_hazard_figure(grids, lines, subs, name="hazard_geomag_efield"):
    norm, vmax = _shared_norm(grids)
    cmap = _trimmed_cmap(EFIELD_CMAP)

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(14, 5.5),
        subplot_kw={"projection": PROJ},
        facecolor="white",
    )
    plt.subplots_adjust(wspace=0.08, left=0.03, right=0.92, top=0.92, bottom=0.05)

    subs_4326 = subs.to_crs(WGS84)
    mesh = None
    for ax, rp in zip((ax_a, ax_b), RPS):
        _setup_map(ax)
        _add_nerc_regions(ax)
        LON, LAT, E = grids[rp]
        mesh = _draw_efield(ax, LON, LAT, E, norm, cmap)
        _draw_lines(ax, lines)
        ax.scatter(
            subs_4326.geometry.x, subs_4326.geometry.y,
            s=1.5, c="black", alpha=0.45,
            transform=PC, zorder=5,
        )
        ax.set_title(LABELS[rp], fontsize=11, fontweight="bold", loc="left", pad=6)

    bbox_b = ax_b.get_position()
    cax = fig.add_axes([bbox_b.x1 + 0.012, bbox_b.y0, 0.012, bbox_b.height])
    cb = fig.colorbar(mesh, cax=cax, orientation="vertical")
    cb.ax.set_ylabel("Geoelectric field (V/km)", rotation=90, labelpad=4, fontsize=8)
    ticks = [t for t in [0.1, 0.5, 1, 5, 10, 25, vmax] if EFIELD_VMIN <= t <= vmax]
    cb.set_ticks(ticks)
    cb.set_ticklabels([f"{t:g}" for t in ticks])
    cb.ax.tick_params(labelsize=7)
    cb.outline.set_visible(False)

    _save(fig, name)


def make_pfail_figure(grids, lines, affs, name="hazard_geomag_pfail"):
    norm, _ = _shared_norm(grids)
    cmap = _trimmed_cmap(EFIELD_CMAP)

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(14, 5.5),
        subplot_kw={"projection": PROJ},
        facecolor="white",
    )
    plt.subplots_adjust(wspace=0.08, left=0.03, right=0.84, top=0.92, bottom=0.05)

    for ax, rp in zip((ax_a, ax_b), RPS):
        _setup_map(ax)
        _add_nerc_regions(ax)
        LON, LAT, E = grids[rp]
        _draw_efield(ax, LON, LAT, E, norm, cmap, alpha=0.45)
        _draw_lines(ax, lines)
        _draw_pfail_scatter(ax, affs.get(rp))
        ax.set_title(LABELS[rp], fontsize=11, fontweight="bold", loc="left", pad=6)

    bbox_b = ax_b.get_position()
    lax = fig.add_axes([bbox_b.x1 + 0.014, bbox_b.y0, 0.12, bbox_b.height])
    lax.axis("off")
    handles = [
        Line2D([0], [0], marker="o", linestyle="none",
               markerfacecolor=col, markeredgecolor="black",
               markersize=np.sqrt(sz) * 0.7, label=lbl)
        for lbl, col, sz in zip(P_LABELS, P_COLORS, P_SIZES)
    ]
    lax.legend(
        handles=handles,
        title="Failure prob.",
        loc="center left",
        frameon=False,
        fontsize=8, title_fontsize=9,
        labelspacing=1.6,
        handletextpad=0.8,
        borderaxespad=0.0,
    )

    _save(fig, name)


def main():
    apply_style()
    lines = load_lines()
    subs  = load_subs()

    grids = {rp: load_efield_grid(rp=rp) for rp in RPS}
    affs = {}
    for rp in RPS:
        p = HOTSPOTS_DIR / f"affected_subs_geomag_{rp}yr.parquet"
        affs[rp] = gpd.read_parquet(p) if p.exists() else None
        if affs[rp] is None:
            log.warning("affected_subs_geomag_%dyr.parquet missing", rp)

    make_hazard_figure(grids, lines, subs)
    make_pfail_figure(grids, lines, affs)
    return 0


if __name__ == "__main__":
    sys.exit(main())