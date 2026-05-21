# viz/landslide_hazard.py
# Role: figure showing landslide susceptibility over the US HV power network
# Author: Dennies Bor
# Description: reads data/hotspots/{subs,lines}_landslide.parquet, builds combined
#              n10/lw raster background, and writes figures/landslide_hazard_exposure.{pdf,png}.

from __future__ import annotations

import sys

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import geopandas as gpd
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from rasterio.enums import Resampling
from rasterio.warp import calculate_default_transform, reproject, transform_bounds

from configs import FIGURE_DIR, HOTSPOTS_DIR, WGS84, apply_style, get_logger
from utils import load_landslide_rasters, load_lines, load_subs

log = get_logger("viz_landslide")

PROJ = ccrs.LambertConformal(central_longitude=-97, central_latitude=38)
PC = ccrs.PlateCarree()
EXTENT = [-120, -75, 23, 50]
LINE_C = "#DAA520"
HV_KV = 345.0

LS_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "landslide",
    ["#f5f5f5", "#d9f0a3", "#addd8e", "#78c679", "#31a354", "#006837", "#4d2600"],
    N=256,
)
LS_CMAP.set_bad(alpha=0)
LS_NORM = mcolors.Normalize(vmin=0, vmax=81)
CB_TICKS = [0, 20, 40, 60, 81]
CB_LABELS = ["0", "20", "40", "60", "81"]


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
    hv_lines = lines[lines["V"] >= kv].copy()
    valid = set(hv_lines["name"].astype(str))

    hv_subs = subs[
        subs["connected_tl_id"].apply(lambda x: _has_valid_tl_id(x, valid))
    ].copy()

    return hv_subs, hv_lines


def _hotspots(subs_ls: gpd.GeoDataFrame, lines_ls: gpd.GeoDataFrame):
    """Return top 5 percent exposed substations and lines."""
    p95_sub = subs_ls["ls_susc"].quantile(0.95)
    p95_line = lines_ls["ls_p95"].quantile(0.95)

    hot_subs = subs_ls[subs_ls["ls_susc"] >= p95_sub].copy()
    hot_lines = lines_ls[lines_ls["ls_p95"] >= p95_line].copy()

    log.info(
        "hotspots: %d subs >= %.2f, %d lines >= %.2f",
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


def _nodata(path):
    """Return raster nodata value."""
    with rasterio.open(path) as src:
        return src.nodata if src.nodata is not None else 2147483647


def _read_landslide_background(n10_raster, lw_raster, scale: int = 8):
    """Read combined n10/lw susceptibility raster in EPSG:4326."""
    dst_crs = WGS84
    n10_nodata = _nodata(n10_raster)
    lw_nodata = _nodata(lw_raster)

    with rasterio.open(n10_raster) as src:
        transform, width, height = calculate_default_transform(
            src.crs,
            dst_crs,
            max(1, src.width // scale),
            max(1, src.height // scale),
            *src.bounds,
        )
        n10_data = np.full((height, width), np.nan, dtype=float)

        reproject(
            source=rasterio.band(src, 1),
            destination=n10_data,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=n10_nodata,
            dst_transform=transform,
            dst_crs=dst_crs,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )

        n10_data[n10_data == n10_nodata] = np.nan
        n10_data[n10_data <= 0] = np.nan

        bounds = transform_bounds(src.crs, dst_crs, *src.bounds)
        extent_img = [bounds[0], bounds[2], bounds[1], bounds[3]]

    with rasterio.open(lw_raster) as src:
        lw_data = np.full((height, width), np.nan, dtype=float)

        reproject(
            source=rasterio.band(src, 1),
            destination=lw_data,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=lw_nodata,
            dst_transform=transform,
            dst_crs=dst_crs,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )

        lw_data[lw_data == lw_nodata] = np.nan
        lw_data[lw_data <= 0] = np.nan

    with np.errstate(invalid="ignore"):
        ls_data = np.nanmean(np.stack([n10_data, lw_data]), axis=0)
    ls_data[np.isnan(n10_data) & np.isnan(lw_data)] = np.nan

    return ls_data, extent_img


def main() -> int:
    apply_style()

    subs_ls = gpd.read_parquet(HOTSPOTS_DIR / "subs_landslide.parquet")
    lines_ls = gpd.read_parquet(HOTSPOTS_DIR / "lines_landslide.parquet")

    hv_subs, hv_lines = _hv_filter(load_subs(), load_lines())
    subs_ls_hv, lines_ls_hv = _hv_filter(subs_ls, lines_ls)
    hot_subs, hot_lines = _hotspots(subs_ls_hv, lines_ls_hv)

    hot_subs_4326 = hot_subs.to_crs(WGS84)
    hot_lines_4326 = hot_lines.to_crs(WGS84)
    hv_subs_4326 = hv_subs.to_crs(WGS84)
    hv_lines_4326 = hv_lines.to_crs(WGS84)

    hv_segments = _line_segments(hv_lines_4326.geometry)
    hot_segments = _line_segments(hot_lines_4326.geometry)

    n10_raster, lw_raster = load_landslide_rasters()
    ls_data, extent_img = _read_landslide_background(n10_raster, lw_raster)

    fig = plt.figure(figsize=(10, 6), facecolor="white")
    ax = fig.add_subplot(1, 1, 1, projection=PROJ)

    ax.set_extent(EXTENT, crs=PC)
    ax.add_feature(cfeature.LAND, facecolor="#f5f5f5", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#e6f2ff", zorder=0)
    ax.add_feature(cfeature.LAKES, facecolor="#e6f2ff", zorder=0)
    ax.add_feature(cfeature.STATES, edgecolor="gray", linewidth=0.25, zorder=1)
    ax.add_feature(cfeature.BORDERS, edgecolor="black", linewidth=0.5, zorder=1)
    ax.add_feature(cfeature.COASTLINE, edgecolor="black", linewidth=0.4, zorder=1)

    im = ax.imshow(
        ls_data,
        origin="upper",
        extent=extent_img,
        transform=PC,
        cmap=LS_CMAP,
        norm=LS_NORM,
        alpha=0.75,
        interpolation="bilinear",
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

    if len(hot_subs_4326) > 0:
        ax.scatter(
            hot_subs_4326.geometry.x,
            hot_subs_4326.geometry.y,
            c=hot_subs_4326["ls_susc"].clip(0, 81),
            s=18,
            cmap=LS_CMAP,
            norm=LS_NORM,
            marker="s",
            edgecolors="black",
            linewidths=0.5,
            alpha=1.0,
            transform=PC,
            zorder=6,
        )

    cax = inset_axes(
        ax,
        width="30%",
        height="4%",
        loc="lower right",
        bbox_to_anchor=(-0.1, 0.05, 1, 1),
        bbox_transform=ax.transAxes,
        borderpad=0,
    )
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks(CB_TICKS)
    cb.set_ticklabels(CB_LABELS)
    cb.ax.set_title("Susceptibility (0-81)", fontsize=8, pad=3)
    cb.ax.tick_params(labelsize=8)
    cb.outline.set_visible(False)

    ax.text(
        0.0,
        1.10,
        "Landslide susceptibility and US high-voltage power grid",
        fontsize=11,
        transform=ax.transAxes,
    )
    ax.text(
        0.0,
        1.04,
        "USGS landslide susceptibility, combined model",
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
    pdf_out = FIGURE_DIR / "landslide_hazard_exposure.pdf"
    png_out = FIGURE_DIR / "landslide_hazard_exposure.png"

    plt.savefig(pdf_out, bbox_inches="tight", facecolor="white")
    plt.savefig(png_out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    log.info("wrote %s, %s", pdf_out.name, png_out.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
