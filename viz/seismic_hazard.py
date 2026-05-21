# viz/seismic_hazard.py
# Role: figure showing seismic PGA exposure over the US HV power network
# Author: Dennies Bor
# Description: reads data/hotspots/{subs,lines}_seismic.parquet, builds a PGA surface
#              from the USGS map points, and writes seismic_hazard_exposure.{pdf,png}.

from __future__ import annotations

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
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter

from configs import FIGURE_DIR, HOTSPOTS_DIR, WGS84, apply_style, get_logger
from utils import conus_mask, load_lines, load_seismic_pga_map, load_subs

log = get_logger("viz_seismic")

PROJ = ccrs.LambertConformal(central_longitude=-97, central_latitude=38)
PC = ccrs.PlateCarree()
EXTENT = [-125, -66, 22, 50]
LINE_C = "#DAA520"
HV_KV = 345.0

SEIS_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "seis",
    ["#ffffff", "#fee8c8", "#fdbb84", "#e34a33", "#7f0000"],
    N=256,
)
SEIS_NORM = mcolors.LogNorm(vmin=0.01, vmax=1.0)
CB_TICKS = [0.01, 0.1, 1.0]
CB_LABELS = ["0.01", "0.1", "1.0"]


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


def _hotspots(subs_seis: gpd.GeoDataFrame, lines_seis: gpd.GeoDataFrame):
    """Return top 5 percent exposed substations and lines."""
    p95_sub = subs_seis["pga_475"].quantile(0.95)
    p95_line = lines_seis["sa_p95"].quantile(0.95)

    hot_subs = subs_seis[subs_seis["pga_475"] >= p95_sub].copy()
    hot_lines = lines_seis[lines_seis["sa_p95"] >= p95_line].copy()

    log.info(
        "hotspots: %d subs >= %.4fg, %d lines >= %.4fg",
        len(hot_subs),
        p95_sub,
        len(hot_lines),
        p95_line,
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


def _pga_surface(pga_gdf: gpd.GeoDataFrame):
    """Interpolate PGA points to a smoothed plotting grid."""
    pga_4326 = pga_gdf.to_crs(WGS84)
    pga_pts = np.array([(g.x, g.y) for g in pga_4326.geometry])
    pga_vals = pga_4326["475"].values

    gx = np.linspace(EXTENT[0], EXTENT[1], 500)
    gy = np.linspace(EXTENT[2], EXTENT[3], 350)
    gx_grid, gy_grid = np.meshgrid(gx, gy)

    inside   = conus_mask(gx_grid, gy_grid)
    pga_grid = griddata(pga_pts, pga_vals, (gx_grid, gy_grid), method="linear")
    # zero outside CONUS before smoothing so ocean values don't bleed in
    pga_grid = gaussian_filter(np.where(inside, np.nan_to_num(pga_grid, nan=0.0), 0.0), sigma=2.5)
    pga_grid = np.where(inside, np.clip(pga_grid, 0.01, 1.0), np.nan)

    return gx_grid, gy_grid, pga_grid


def main() -> int:
    apply_style()

    subs_seis = gpd.read_parquet(HOTSPOTS_DIR / "subs_seismic.parquet")
    lines_seis = gpd.read_parquet(HOTSPOTS_DIR / "lines_seismic.parquet")

    hv_subs, hv_lines = _hv_filter(load_subs(), load_lines())
    subs_seis_hv, lines_seis_hv = _hv_filter(subs_seis, lines_seis)
    hot_subs, hot_lines = _hotspots(subs_seis_hv, lines_seis_hv)

    hv_subs_4326 = hv_subs.to_crs(WGS84)
    hv_lines_4326 = hv_lines.to_crs(WGS84)
    hot_subs_4326 = hot_subs.to_crs(WGS84)
    hot_lines_4326 = hot_lines.to_crs(WGS84)

    hv_segments = _line_segments(hv_lines_4326.geometry)
    hot_segments = _line_segments(hot_lines_4326.geometry)

    pga_gdf = load_seismic_pga_map()
    gx_grid, gy_grid, pga_grid = _pga_surface(pga_gdf)

    fig = plt.figure(figsize=(10, 6), facecolor="white")
    ax = fig.add_subplot(1, 1, 1, projection=PROJ)

    ax.set_extent(EXTENT, crs=PC)
    ax.add_feature(cfeature.LAND, facecolor="#f5f5f5", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#e6f2ff", zorder=0)
    ax.add_feature(cfeature.LAKES, facecolor="#e6f2ff", zorder=0)
    ax.add_feature(cfeature.STATES, edgecolor="gray", linewidth=0.25, zorder=1)
    ax.add_feature(cfeature.BORDERS, edgecolor="black", linewidth=0.5, zorder=1)
    ax.add_feature(cfeature.COASTLINE, edgecolor="black", linewidth=0.4, zorder=1)

    levels = np.exp(np.linspace(np.log(0.01), np.log(1.0), 14))
    im = ax.contourf(
        gx_grid,
        gy_grid,
        pga_grid,
        levels=levels,
        cmap=SEIS_CMAP,
        norm=SEIS_NORM,
        alpha=0.75,
        transform=PC,
        zorder=2,
        extend="both",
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

    if len(hot_subs_4326) > 0:
        ax.scatter(
            hot_subs_4326.geometry.x,
            hot_subs_4326.geometry.y,
            c=hot_subs_4326["pga_475"].clip(0.01, 1.0),
            s=14,
            cmap=SEIS_CMAP,
            norm=SEIS_NORM,
            marker="s",
            edgecolors="black",
            linewidths=0.4,
            alpha=1.0,
            transform=PC,
            zorder=6,
        )

    cax = inset_axes(
        ax,
        width="30%",
        height="4%",
        loc="lower right",
        bbox_to_anchor=(-0.05, 0.05, 1, 1),
        bbox_transform=ax.transAxes,
        borderpad=0,
    )
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks(CB_TICKS)
    cb.set_ticklabels(CB_LABELS)
    cb.ax.set_title("PGA (g)", fontsize=8, pad=3)
    cb.ax.tick_params(labelsize=8)
    cb.outline.set_visible(False)

    ax.text(
        0.0,
        1.10,
        "Seismic hazard and exposed US high-voltage power grid",
        fontsize=11,
        transform=ax.transAxes,
    )
    ax.text(
        0.0,
        1.04,
        "USGS NSHM 475-year return period PGA (10% in 50 years)",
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
            Line2D(
                [0],
                [0],
                marker="s",
                ls="None",
                color="red",
                markeredgecolor="black",
                markeredgewidth=0.3,
                markersize=5,
                label="Exposed substations",
            ),
        ],
        loc="lower left",
        frameon=False,
        fontsize=8,
    )

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    pdf_out = FIGURE_DIR / "seismic_hazard_exposure.pdf"
    png_out = FIGURE_DIR / "seismic_hazard_exposure.png"

    plt.savefig(pdf_out, bbox_inches="tight", facecolor="white")
    plt.savefig(png_out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    log.info("wrote %s, %s", pdf_out.name, png_out.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
