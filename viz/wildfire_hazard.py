# viz/wildfire_hazard.py
# Role: figure showing wildfire hazard exposure over the US HV power network
# Author: Dennies Bor
# Description: reads data/hotspots/{subs,lines}_wildfire.parquet, uses USFS WHP 2023
#              continuous raster as background, and writes wildfire_hazard_exposure.{pdf,png}.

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
from utils import load_lines, load_subs, load_wildfire_rasters

log = get_logger("viz_wildfire")

PROJ = ccrs.LambertConformal(central_longitude=-97, central_latitude=38)
PC = ccrs.PlateCarree()
EXTENT = [-120, -75, 23, 50]
LINE_C = "#DAA520"
HV_KV = 345.0

FIRE_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "fire",
    ["#ffffb2", "#fecc5c", "#fd8d3c", "#f03b20", "#bd0026", "#67000d"],
    N=256,
)
FIRE_CMAP.set_bad(alpha=0)
FIRE_NORM = mcolors.LogNorm(vmin=50, vmax=18176)
CB_TICKS = [50, 200, 500, 2000, 18000]
CB_LABELS = ["50", "200", "500", "2k", "18k"]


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


def _hotspots(subs_wf: gpd.GeoDataFrame, lines_wf: gpd.GeoDataFrame):
    """Return top 5 percent exposed substations and lines."""
    p95_sub = subs_wf["whp_cnt"].quantile(0.95)
    p95_line = lines_wf["whp_p95"].quantile(0.95)

    hot_subs = subs_wf[subs_wf["whp_cnt"] >= p95_sub].copy()
    hot_lines = lines_wf[lines_wf["whp_p95"] >= p95_line].copy()

    log.info(
        "hotspots: %d subs >= %.0f, %d lines >= %.0f",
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


def _read_whp_background(whp_cnt_raster, scale: int = 4):
    """Read WHP continuous raster as a downsampled EPSG:4326 array."""
    dst_crs = WGS84
    whp_cnt_nodata = 2147483647

    with rasterio.open(whp_cnt_raster) as src:
        if src.nodata is not None:
            whp_cnt_nodata = src.nodata

        transform, width, height = calculate_default_transform(
            src.crs,
            dst_crs,
            max(1, src.width // scale),
            max(1, src.height // scale),
            *src.bounds,
        )
        whp_data = np.full((height, width), np.nan, dtype=float)

        reproject(
            source=rasterio.band(src, 1),
            destination=whp_data,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=whp_cnt_nodata,
            dst_transform=transform,
            dst_crs=dst_crs,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )

        whp_data[whp_data == whp_cnt_nodata] = np.nan
        whp_data[whp_data <= 0] = np.nan

        bounds = transform_bounds(src.crs, dst_crs, *src.bounds)
        extent_img = [bounds[0], bounds[2], bounds[1], bounds[3]]

    return whp_data, extent_img


def main() -> int:
    apply_style()

    subs_wf = gpd.read_parquet(HOTSPOTS_DIR / "subs_wildfire.parquet")
    lines_wf = gpd.read_parquet(HOTSPOTS_DIR / "lines_wildfire.parquet")

    hv_subs, hv_lines = _hv_filter(load_subs(), load_lines())
    subs_wf_hv, lines_wf_hv = _hv_filter(subs_wf, lines_wf)
    hot_subs, hot_lines = _hotspots(subs_wf_hv, lines_wf_hv)

    hot_subs_4326 = hot_subs.to_crs(WGS84)
    hot_lines_4326 = hot_lines.to_crs(WGS84)
    hv_subs_4326 = hv_subs.to_crs(WGS84)
    hv_lines_4326 = hv_lines.to_crs(WGS84)

    hv_segments = _line_segments(hv_lines_4326.geometry)
    hot_segments = _line_segments(hot_lines_4326.geometry)

    whp_cnt_raster, _ = load_wildfire_rasters()
    whp_data, extent_img = _read_whp_background(whp_cnt_raster)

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
        whp_data,
        origin="upper",
        extent=extent_img,
        transform=PC,
        cmap=FIRE_CMAP,
        norm=FIRE_NORM,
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
            c=hot_subs_4326["whp_cnt"].clip(50, 18176),
            s=14,
            cmap=FIRE_CMAP,
            norm=FIRE_NORM,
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
        bbox_to_anchor=(-0.1, 0.05, 1, 1),
        bbox_transform=ax.transAxes,
        borderpad=0,
    )
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks(CB_TICKS)
    cb.set_ticklabels(CB_LABELS)
    cb.ax.set_title("WHP (count)", fontsize=8, pad=3)
    cb.ax.tick_params(labelsize=8)
    cb.outline.set_visible(False)

    ax.text(
        0.0,
        1.10,
        "Wildfire hazard and US high-voltage power grid",
        fontsize=11,
        transform=ax.transAxes,
    )
    ax.text(
        0.0,
        1.04,
        "USFS Wildfire Hazard Potential 2023, continuous score",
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
    pdf_out = FIGURE_DIR / "wildfire_hazard_exposure.pdf"
    png_out = FIGURE_DIR / "wildfire_hazard_exposure.png"

    plt.savefig(pdf_out, bbox_inches="tight", facecolor="white")
    plt.savefig(png_out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    log.info("wrote %s, %s", pdf_out.name, png_out.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
