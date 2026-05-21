# viz/tornado_hazard.py
# Role: figure showing tornado exposure over the US HV power network
# Author: Dennies Bor
# Description: reads data/hotspots/{subs,lines}_tornado.parquet, builds a tornado-track
#              density surface, and writes tornado_hazard_exposure.{pdf,png}.

from __future__ import annotations

import argparse
import sys

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import geopandas as gpd
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.ndimage import gaussian_filter
from scipy.stats import gaussian_kde

from configs import FIGURE_DIR, HOTSPOTS_DIR, WGS84, apply_style, get_logger
from utils import load_lines, load_subs, load_tornado_tracks

log = get_logger("viz_tornado")

PROJ = ccrs.LambertConformal(central_longitude=-97, central_latitude=38)
PC = ccrs.PlateCarree()
EXTENT = [-120, -75, 23, 50]
LINE_C = "#DAA520"
HV_KV = 345.0
METRIC_CRS = "EPSG:5070"

TORN_CMAP_BG = mcolors.LinearSegmentedColormap.from_list(
    "tornado_bg",
    ["#f7f7f7", "#d9d9d9", "#969696", "#525252", "#252525"],
    N=256,
)
TORN_CMAP_BG.set_bad(alpha=0)
EF_COLORS = ["#fee08b", "#f46d43", "#d73027", "#7f0000"]


def _is_missing(value) -> bool:
    """Safe missing-value check for scalars pulled from object columns."""
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _has_valid_tl_id(value, valid: set[str]) -> bool:
    """True when connected_tl_id contains at least one surviving line id."""
    if value is None or _is_missing(value):
        return False

    if isinstance(value, (str, bytes)):
        return str(value) in valid

    try:
        vals = list(value)
    except TypeError:
        return str(value) in valid

    if not vals:
        return False

    return any(str(x) in valid for x in vals if not _is_missing(x))


def _hv_filter(subs: gpd.GeoDataFrame, lines: gpd.GeoDataFrame, kv: float = HV_KV):
    """Return HV lines and substations connected to them."""
    v = pd.to_numeric(lines["V"], errors="coerce")
    hv_lines = lines[v >= kv].copy()
    valid = set(hv_lines["name"].astype(str))

    hv_subs = subs[
        subs["connected_tl_id"].apply(lambda x: _has_valid_tl_id(x, valid))
    ].copy()

    return hv_subs, hv_lines


def _clean_tracks(torn_raw: gpd.GeoDataFrame, *, start_year: int) -> gpd.GeoDataFrame:
    """Keep known-magnitude tornado tracks from start_year onward."""
    torn = torn_raw.copy()

    for col in ("mag", "yr"):
        if col not in torn.columns:
            raise ValueError(f"tornado tracks missing column: {col}")
        torn[col] = pd.to_numeric(torn[col], errors="coerce")

    torn = torn[
        (torn["mag"] >= 0)
        & (torn["yr"] >= start_year)
        & torn.geometry.notna()
        & ~torn.geometry.is_empty
    ].copy()

    if len(torn) == 0:
        raise ValueError(
            f"no tornado tracks left after filtering to yr >= {start_year}"
        )

    return torn


def _hotspots(subs_torn: gpd.GeoDataFrame, lines_torn: gpd.GeoDataFrame):
    """Return top 5 percent exposed substations and lines."""
    lines_ok = lines_torn.dropna(subset=["annual_ef2plus_rate"]).copy()
    subs_ok = subs_torn.dropna(subset=["annual_ef2plus_rate"]).copy()

    p95_line = lines_ok["annual_ef2plus_rate"].quantile(0.95)
    p95_sub = subs_ok["annual_ef2plus_rate"].quantile(0.95)

    hot_lines = lines_ok[lines_ok["annual_ef2plus_rate"] >= p95_line].copy()
    hot_subs = subs_ok[subs_ok["annual_ef2plus_rate"] >= p95_sub].copy()

    log.info(
        "hotspots: %d lines >= %.4f EF2+/yr, %d subs >= %.4f EF2+/yr",
        len(hot_lines),
        p95_line,
        len(hot_subs),
        p95_sub,
    )
    return hot_subs, hot_lines


def _line_segments(geoms) -> list[list[tuple[float, float]]]:
    """Convert LineString/MultiLineString geometries to matplotlib segments."""
    segments = []

    for geom in geoms:
        if geom is None or geom.is_empty:
            continue

        if geom.geom_type == "LineString":
            segments.append(list(geom.coords))
        elif geom.geom_type == "MultiLineString":
            segments.extend(list(part.coords) for part in geom.geoms)

    return segments


def _tornado_density(torn: gpd.GeoDataFrame):
    """Build normalized KDE surface from tornado track centroids."""
    torn_4326 = torn.to_crs(WGS84)
    torn_pts = np.array([(g.centroid.x, g.centroid.y) for g in torn_4326.geometry])

    gx = np.linspace(EXTENT[0], EXTENT[1], 400)
    gy = np.linspace(EXTENT[2], EXTENT[3], 300)
    gx_grid, gy_grid = np.meshgrid(gx, gy)

    kde = gaussian_kde(torn_pts.T, bw_method=0.03)
    density = kde(np.vstack([gx_grid.ravel(), gy_grid.ravel()])).reshape(gx_grid.shape)
    density = gaussian_filter(density, sigma=2)

    dmin = float(np.nanmin(density))
    dmax = float(np.nanmax(density))
    density = (density - dmin) / (dmax - dmin)

    return gx_grid, gy_grid, density


def main(*, start_year: int = 1996) -> int:
    apply_style()

    subs_torn = gpd.read_parquet(HOTSPOTS_DIR / "subs_tornado.parquet")
    lines_torn = gpd.read_parquet(HOTSPOTS_DIR / "lines_tornado.parquet")

    hv_subs, hv_lines = _hv_filter(load_subs(), load_lines())
    subs_torn_hv, lines_torn_hv = _hv_filter(subs_torn, lines_torn)
    hot_subs, hot_lines = _hotspots(subs_torn_hv, lines_torn_hv)

    hot_subs_4326 = hot_subs.to_crs(WGS84)
    hot_lines_4326 = hot_lines.to_crs(WGS84)
    hv_subs_4326 = hv_subs.to_crs(WGS84)
    hv_lines_4326 = hv_lines.to_crs(WGS84)

    hv_segments = _line_segments(hv_lines_4326.geometry)
    hot_segments = _line_segments(hot_lines_4326.geometry)

    torn = _clean_tracks(load_tornado_tracks(), start_year=start_year)
    gx_grid, gy_grid, density = _tornado_density(torn)

    fig = plt.figure(figsize=(10, 6), facecolor="white")
    ax = fig.add_subplot(1, 1, 1, projection=PROJ)

    ax.set_extent(EXTENT, crs=PC)
    ax.add_feature(cfeature.LAND, facecolor="#f5f5f5", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#e6f2ff", zorder=0)
    ax.add_feature(cfeature.LAKES, facecolor="#e6f2ff", zorder=0)
    ax.add_feature(cfeature.STATES, edgecolor="gray", linewidth=0.25, zorder=1)
    ax.add_feature(cfeature.BORDERS, edgecolor="black", linewidth=0.5, zorder=1)
    ax.add_feature(cfeature.COASTLINE, edgecolor="black", linewidth=0.4, zorder=1)

    ax.contourf(
        gx_grid,
        gy_grid,
        density,
        levels=np.linspace(0, 1, 12),
        cmap=TORN_CMAP_BG,
        alpha=0.7,
        transform=PC,
        zorder=2,
    )

    if hv_segments:
        ax.add_collection(
            LineCollection(
                hv_segments,
                linewidths=0.5,
                colors=LINE_C,
                alpha=0.4,
                transform=PC,
                zorder=3,
            )
        )

    if len(hv_subs_4326) > 0:
        ax.scatter(
            hv_subs_4326.geometry.x,
            hv_subs_4326.geometry.y,
            s=3,
            c="black",
            alpha=0.3,
            linewidths=0,
            transform=PC,
            zorder=4,
        )

    if hot_segments:
        ax.add_collection(
            LineCollection(
                hot_segments,
                linewidths=1.0,
                colors="red",
                alpha=0.8,
                transform=PC,
                zorder=5,
            )
        )

    for ef, color in zip([2, 3, 4, 5], EF_COLORS):
        mask = hot_subs_4326["max_mag"].astype("Int64") == ef
        if int(mask.sum()) == 0:
            continue

        ax.scatter(
            hot_subs_4326[mask].geometry.x,
            hot_subs_4326[mask].geometry.y,
            c=color,
            s=14,
            marker="s",
            edgecolors="black",
            linewidths=0.4,
            alpha=1.0,
            transform=PC,
            zorder=6,
        )

    cax = inset_axes(
        ax,
        width="25%",
        height="4%",
        loc="lower right",
        bbox_to_anchor=(-0.1, 0.05, 1, 1),
        bbox_transform=ax.transAxes,
        borderpad=0,
    )
    sm = plt.cm.ScalarMappable(
        cmap=TORN_CMAP_BG,
        norm=mcolors.Normalize(vmin=0, vmax=1),
    )
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 0.5, 1.0])
    cb.set_ticklabels(["Low", "Med", "High"])
    cb.ax.set_title("Tornado density", fontsize=8, pad=3)
    cb.ax.tick_params(labelsize=8)
    cb.outline.set_visible(False)

    ax.text(
        0.0,
        1.10,
        "Tornado hazard and US high-voltage power grid",
        fontsize=11,
        transform=ax.transAxes,
    )
    ax.text(
        0.0,
        1.04,
        f"Storm Prediction Center tornado tracks {start_year}-{int(torn['yr'].max())}",
        fontsize=10,
        transform=ax.transAxes,
    )

    ax.legend(
        handles=[
            Line2D(
                [0],
                [0],
                color=LINE_C,
                linewidth=1.0,
                alpha=0.7,
                label=f"Lines >={int(HV_KV)} kV",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                ls="None",
                color="black",
                markersize=3,
                alpha=0.5,
                label=f"Substations >={int(HV_KV)} kV",
            ),
            Line2D(
                [0],
                [0],
                color="red",
                linewidth=1.2,
                alpha=0.9,
                label="Exposed lines",
            ),
            *[
                Line2D(
                    [0],
                    [0],
                    marker="s",
                    ls="None",
                    color=color,
                    markeredgecolor="black",
                    markeredgewidth=0.3,
                    markersize=5,
                    label=f"Exposed substations (EF{ef})",
                )
                for color, ef in zip(EF_COLORS, [2, 3, 4, 5])
            ],
        ],
        loc="lower left",
        frameon=False,
        fontsize=8,
    )

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    pdf_out = FIGURE_DIR / "tornado_hazard_exposure.pdf"
    png_out = FIGURE_DIR / "tornado_hazard_exposure.png"

    plt.savefig(pdf_out, bbox_inches="tight", facecolor="white")
    plt.savefig(png_out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    log.info("wrote %s, %s", pdf_out.name, png_out.name)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-year", type=int, default=1996)
    a = ap.parse_args()
    sys.exit(main(start_year=a.start_year))
