# viz/fzg_hazard.py
# Role: figure showing 50-yr return period Sperry-Piltz Ice Accumulation index over the US HV grid
# Author: Dennies Bor
# Description: reads data/hotspots/{subs,lines}_fzg.parquet plus state polygons joined to
#              the Coburn et al. (2024) atlas for the background; writes
#              figures/fzg_hazard_exposure.{pdf,png}.
#
# Source: Coburn, J., Barthelmie, R. J., & Pryor, S. C. (2024). Quantifying the compound
#         hazard of freezing rain and wind gusts across CONUS. Environmental Research
#         Letters, 19(4), 044016. https://doi.org/10.1088/1748-9326/ad30a4

from __future__ import annotations

import sys

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from configs import FIGURE_DIR, HOTSPOTS_DIR, WGS84, apply_style, get_logger
from utils import load_fzg_atlas, load_lines, load_states, load_subs

log = get_logger("viz_fzg")

PROJ = ccrs.LambertConformal(central_longitude=-97, central_latitude=38)
PC = ccrs.PlateCarree()
EXTENT = [-120, -75, 23, 50]
LINE_C = "#DAA520"
HV_KV = 345.0

NAME_TO_USPS = {
    "Alabama":"AL","Arizona":"AZ","Arkansas":"AR","California":"CA","Colorado":"CO",
    "Connecticut":"CT","Delaware":"DE","Florida":"FL","Georgia":"GA","Idaho":"ID",
    "Illinois":"IL","Indiana":"IN","Iowa":"IA","Kansas":"KS","Kentucky":"KY",
    "Louisiana":"LA","Maine":"ME","Maryland":"MD","Massachusetts":"MA","Michigan":"MI",
    "Minnesota":"MN","Mississippi":"MS","Missouri":"MO","Montana":"MT","Nebraska":"NE",
    "Nevada":"NV","New Hampshire":"NH","New Jersey":"NJ","New Mexico":"NM","New York":"NY",
    "North Carolina":"NC","North Dakota":"ND","Ohio":"OH","Oklahoma":"OK","Oregon":"OR",
    "Pennsylvania":"PA","Rhode Island":"RI","South Carolina":"SC","South Dakota":"SD",
    "Tennessee":"TN","Texas":"TX","Utah":"UT","Vermont":"VT","Virginia":"VA",
    "Washington":"WA","West Virginia":"WV","Wisconsin":"WI","Wyoming":"WY",
}

# Categorical SPI colormap 0 (none) -> 5 (catastrophic)
SPI_COLORS = ["#f7f7f7", "#fee5d9", "#fcae91", "#fb6a4a", "#de2d26", "#a50f15"]
FZ_CMAP = ListedColormap(SPI_COLORS)
FZ_CMAP.set_bad(alpha=0)
FZ_NORM = BoundaryNorm(
    boundaries=[-0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5],
    ncolors=6,
)


def _is_missing(value) -> bool:
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _has_valid_tl_id(value, valid: set[str]) -> bool:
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
    hv_lines = lines[lines["V"] >= kv].copy()
    valid = set(hv_lines["name"].astype(str))
    hv_subs = subs[
        subs["connected_tl_id"].apply(lambda x: _has_valid_tl_id(x, valid))
    ].copy()
    return hv_subs, hv_lines


def _hotspots(subs_fzg: gpd.GeoDataFrame, lines_fzg: gpd.GeoDataFrame):
    """SPI = 5 (catastrophic tier per Coburn et al. Fig 1b)."""
    hot_subs = subs_fzg[subs_fzg["SPI_50RP"] >= 5].copy()
    hot_lines = lines_fzg[lines_fzg["spi_max"] >= 5].copy()
    log.info("hotspots: %d subs (SPI=5), %d lines (SPI=5)", len(hot_subs), len(hot_lines))
    return hot_subs, hot_lines


def _line_segments(geoms) -> list[list[tuple[float, float]]]:
    segments = []
    for geom in geoms:
        if geom is None or geom.is_empty:
            continue
        if geom.geom_type == "LineString":
            segments.append(list(geom.coords))
        elif geom.geom_type == "MultiLineString":
            segments.extend(list(part.coords) for part in geom.geoms)
    return segments


def _state_hazard_layer() -> gpd.GeoDataFrame:
    """State polygons colored by SPI_50RP for the choropleth background."""
    fz_states = load_fzg_atlas(sheet_name="State_Summary")
    fz_states["STATE"] = fz_states["STATE"].astype(str).str.strip("'").str.strip()
    fz_states["STUSPS"] = fz_states["STATE"].map(NAME_TO_USPS)
    for c in ("R_50RP", "G_50RP", "SPI_50RP"):
        fz_states[c] = pd.to_numeric(fz_states[c], errors="coerce")

    states = load_states()
    states_fz = states.merge(
        fz_states[["STUSPS", "R_50RP", "G_50RP", "SPI_50RP"]],
        on="STUSPS", how="left",
    )
    return states_fz[["STUSPS", "R_50RP", "G_50RP", "SPI_50RP", "geometry"]].to_crs(WGS84)


def main() -> int:
    apply_style()

    subs_fzg = gpd.read_parquet(HOTSPOTS_DIR / "subs_fzg.parquet")
    lines_fzg = gpd.read_parquet(HOTSPOTS_DIR / "lines_fzg.parquet")

    hv_subs, hv_lines = _hv_filter(load_subs(), load_lines())
    subs_fzg_hv, lines_fzg_hv = _hv_filter(subs_fzg, lines_fzg)
    hot_subs, hot_lines = _hotspots(subs_fzg_hv, lines_fzg_hv)

    hot_subs = hot_subs.to_crs(WGS84)
    hot_lines = hot_lines.to_crs(WGS84)
    hv_subs = hv_subs.to_crs(WGS84)
    hv_lines = hv_lines.to_crs(WGS84)

    hv_segments = _line_segments(hv_lines.geometry)
    hot_segments = _line_segments(hot_lines.geometry)

    states_layer = _state_hazard_layer()
    states_layer = states_layer[states_layer["SPI_50RP"].notna()]

    fig = plt.figure(figsize=(10, 6), facecolor="white")
    ax = fig.add_subplot(1, 1, 1, projection=PROJ)
    ax.set_extent(EXTENT, crs=PC)

    ax.add_feature(cfeature.LAND, facecolor="#f5f5f5", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#e6f2ff", zorder=0)
    ax.add_feature(cfeature.LAKES, facecolor="#e6f2ff", zorder=0)
    ax.add_feature(cfeature.STATES, edgecolor="gray", linewidth=0.25, zorder=1)
    ax.add_feature(cfeature.BORDERS, edgecolor="black", linewidth=0.5, zorder=1)
    ax.add_feature(cfeature.COASTLINE, edgecolor="black", linewidth=0.4, zorder=1)

    # State polygons colored by SPI_50RP
    for _, row in states_layer.iterrows():
        geom = row.geometry
        if geom is None:
            continue
        color = FZ_CMAP(FZ_NORM(row["SPI_50RP"]))
        geoms = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
        ax.add_geometries(
            geoms,
            crs=PC,
            facecolor=color,
            edgecolor="none",
            alpha=0.75,
            zorder=2,
        )

    im = plt.cm.ScalarMappable(norm=FZ_NORM, cmap=FZ_CMAP)
    im.set_array([])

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

    if len(hv_subs) > 0:
        ax.scatter(
            hv_subs.geometry.x,
            hv_subs.geometry.y,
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
                linewidths=0.8,
                colors="red",
                alpha=0.8,
                transform=PC,
                zorder=5,
            )
        )

    if len(hot_subs) > 0:
        ax.scatter(
            hot_subs.geometry.x,
            hot_subs.geometry.y,
            s=10,
            c="red",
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
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, 1, 2, 3, 4, 5])
    cb.ax.set_xticklabels(["0", "1", "2", "3", "4", "5"])
    cb.ax.set_title("SPIA index (50-yr RP)", fontsize=8, pad=3)
    cb.ax.tick_params(labelsize=8)
    cb.outline.set_visible(False)

    ax.text(
        0.0,
        1.10,
        "Freezing rain + wind gust (FZG) hazard and US high-voltage power grid",
        fontsize=11,
        transform=ax.transAxes,
    )
    ax.text(
        0.0,
        1.04,
        "Sperry-Piltz Ice Accumulation index, 50-year return period (Coburn et al. 2024)",
        fontsize=10,
        transform=ax.transAxes,
    )

    ax.legend(
        handles=[
            Line2D([0], [0], color=LINE_C, linewidth=1.0, alpha=0.7,
                   label=f"Lines >={int(HV_KV)} kV"),
            Line2D([0], [0], marker="o", ls="None", color="black",
                   markersize=3, alpha=0.5,
                   label=f"Substations >={int(HV_KV)} kV"),
            Line2D([0], [0], color="red", linewidth=1.0, alpha=0.8,
                   label="Hotspot lines (SPI=5)"),
            Line2D([0], [0], marker="s", ls="None", color="red",
                   markeredgecolor="black", markeredgewidth=0.3, markersize=4,
                   label="Hotspot substations (SPI=5)"),
        ],
        loc="lower left",
        frameon=False,
        fontsize=8,
    )

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    pdf_out = FIGURE_DIR / "fzg_hazard_exposure.pdf"
    png_out = FIGURE_DIR / "fzg_hazard_exposure.png"

    plt.savefig(pdf_out, bbox_inches="tight", facecolor="white")
    plt.savefig(png_out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    log.info("wrote %s, %s", pdf_out.name, png_out.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())