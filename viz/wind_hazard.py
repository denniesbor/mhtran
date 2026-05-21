# viz/wind_hazard.py
# Role: figure showing tropical cyclone wind exposure over the US HV power network
# Author: Dennies Bor
# Description: reads data/hotspots/{subs,lines}_wind.parquet, fills county polygons
#              by 100-year TC wind speed, and writes wind_hazard_exposure.{pdf,png}.

from __future__ import annotations

import sys

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import geopandas as gpd
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from configs import FIGURE_DIR, HOTSPOTS_DIR, WGS84, apply_style, get_logger
from utils import load_lines, load_subs, load_tc_wind_exceedances, load_us_counties_2020

log = get_logger("viz_wind")

PROJ = ccrs.LambertConformal(central_longitude=-97, central_latitude=38)
PC = ccrs.PlateCarree()
EXTENT = [-120, -75, 23, 50]
LINE_C = "#DAA520"
HV_KV = 345.0

WIND_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "wind",
    ["#f7fbff", "#c6dbef", "#6baed6", "#2171b5", "#084594", "#00008b"],
    N=256,
)
WIND_CMAP.set_bad(alpha=0)
WIND_NORM = mcolors.Normalize(vmin=20, vmax=55)
CB_TICKS = [20, 30, 40, 50, 55]
CB_LABELS = ["20", "30", "40", "50", "55"]

CONTIGUOUS_FIPS = [
    "01", "04", "05", "06", "08", "09", "10", "11", "12", "13",
    "16", "17", "18", "19", "20", "21", "22", "23", "24", "25",
    "26", "27", "28", "29", "30", "31", "32", "33", "34", "35",
    "36", "37", "38", "39", "40", "41", "42", "44", "45", "46",
    "47", "48", "49", "50", "51", "53", "54", "55", "56",
]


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


def _hotspots(subs_wind: gpd.GeoDataFrame, lines_wind: gpd.GeoDataFrame):
    """Return top 5 percent exposed substations and lines."""
    p95_sub = subs_wind["pe_1pct_maxwind_ms"].quantile(0.95)
    p95_line = lines_wind["wind_p95"].quantile(0.95)

    hot_subs = subs_wind[subs_wind["pe_1pct_maxwind_ms"] >= p95_sub].copy()
    hot_lines = lines_wind[lines_wind["wind_p95"] >= p95_line].copy()

    log.info(
        "hotspots: %d subs >= %.1f m/s, %d lines >= %.1f m/s",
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


def _county_wind() -> gpd.GeoDataFrame:
    """County polygons with TC wind exceedance columns joined by FIPS."""
    tc = load_tc_wind_exceedances()
    counties = load_us_counties_2020()

    counties = counties[counties["STATEFP"].isin(CONTIGUOUS_FIPS)].copy()
    counties_wind = counties.merge(tc, left_on="GEOID", right_on="fips", how="left")

    keep = [
        "GEOID",
        "pe_1pct_maxwind",
        "pe_1pct_maxwind_ms",
        "pe_2pct_maxwind",
        "pe_2pct_maxwind_ms",
        "pe_5pct_maxwind",
        "pe_5pct_maxwind_ms",
        "geometry",
    ]
    return counties_wind[keep].copy()


def main() -> int:
    apply_style()

    subs_wind = gpd.read_parquet(HOTSPOTS_DIR / "subs_wind.parquet")
    lines_wind = gpd.read_parquet(HOTSPOTS_DIR / "lines_wind.parquet")

    hv_subs, hv_lines = _hv_filter(load_subs(), load_lines())
    hot_subs, hot_lines = _hotspots(subs_wind, lines_wind)

    hot_subs_4326 = hot_subs.to_crs(WGS84)
    hot_lines_4326 = hot_lines.to_crs(WGS84)
    all_subs_4326 = hv_subs.to_crs(WGS84)
    hv_lines_4326 = hv_lines.to_crs(WGS84)

    hv_segments = _line_segments(hv_lines_4326.geometry)
    hot_segments = _line_segments(hot_lines_4326.geometry)

    counties_4326 = _county_wind().to_crs(WGS84)
    counties_data = counties_4326[counties_4326["pe_1pct_maxwind_ms"].notna()].copy()

    fig = plt.figure(figsize=(10, 6), facecolor="white")
    ax = fig.add_subplot(1, 1, 1, projection=PROJ)

    ax.set_extent(EXTENT, crs=PC)
    ax.add_feature(cfeature.LAND, facecolor="#f5f5f5", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#e6f2ff", zorder=0)
    ax.add_feature(cfeature.LAKES, facecolor="#e6f2ff", zorder=0)
    ax.add_feature(cfeature.STATES, edgecolor="gray", linewidth=0.25, zorder=1)
    ax.add_feature(cfeature.BORDERS, edgecolor="black", linewidth=0.5, zorder=1)
    ax.add_feature(cfeature.COASTLINE, edgecolor="black", linewidth=0.4, zorder=1)

    for _, row in counties_data.iterrows():
        val = row["pe_1pct_maxwind_ms"]
        geom = row.geometry
        if geom is None:
            continue

        color = WIND_CMAP(WIND_NORM(val))
        geoms = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
        ax.add_geometries(
            geoms,
            crs=PC,
            facecolor=color,
            edgecolor="none",
            alpha=0.75,
            zorder=2,
        )

    im = plt.cm.ScalarMappable(norm=WIND_NORM, cmap=WIND_CMAP)
    im.set_array([])

    if hv_segments:
        ax.add_collection(LineCollection(
            hv_segments,
            linewidths=0.5,
            colors=LINE_C,
            alpha=0.4,
            transform=PC,
            zorder=3,
        ))

    if len(all_subs_4326) > 0:
        ax.scatter(
            all_subs_4326.geometry.x,
            all_subs_4326.geometry.y,
            s=3,
            c="black",
            alpha=0.3,
            linewidths=0,
            transform=PC,
            zorder=4,
        )

    if hot_segments:
        ax.add_collection(LineCollection(
            hot_segments,
            linewidths=0.8,
            colors="red",
            alpha=0.8,
            transform=PC,
            zorder=5,
        ))

    if len(hot_subs_4326) > 0:
        ax.scatter(
            hot_subs_4326.geometry.x,
            hot_subs_4326.geometry.y,
            c=hot_subs_4326["pe_1pct_maxwind_ms"].clip(20, 55),
            s=10,
            cmap=WIND_CMAP,
            norm=WIND_NORM,
            marker="s",
            edgecolors="black",
            linewidths=0.3,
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
    cb.ax.set_title("Wind speed (m/s)", fontsize=8, pad=3)
    cb.ax.tick_params(labelsize=8)
    cb.outline.set_visible(False)

    ax.text(
        0.0,
        1.10,
        "Tropical cyclone wind hazard and US high-voltage power grid",
        fontsize=11,
        transform=ax.transAxes,
    )
    ax.text(
        0.0,
        1.04,
        "NOAA TC wind exceedances — 100-year return period",
        fontsize=10,
        transform=ax.transAxes,
    )

    ax.legend(
        handles=[
            Line2D([0], [0], color=LINE_C, linewidth=1.0, alpha=0.7,
                   label=f"Lines >={int(HV_KV)} kV"),
            Line2D([0], [0], marker="o", ls="None", color="black",
                   markersize=3, alpha=0.5, label=f"Substations >={int(HV_KV)} kV"),
            Line2D([0], [0], color="red", linewidth=1.0, alpha=0.8,
                   label="Exposed lines"),
            Line2D([0], [0], marker="s", ls="None", color="red",
                   markeredgecolor="black", markeredgewidth=0.3, markersize=4,
                   label="Exposed substations"),
        ],
        loc="lower left",
        frameon=False,
        fontsize=8,
    )

    plt.tight_layout()

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    pdf_out = FIGURE_DIR / "wind_hazard_exposure.pdf"
    png_out = FIGURE_DIR / "wind_hazard_exposure.png"

    plt.savefig(pdf_out, bbox_inches="tight", facecolor="white")
    plt.savefig(png_out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    log.info("wrote %s, %s", pdf_out.name, png_out.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())