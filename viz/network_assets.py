# viz/network_assets.py
# Role: single-panel map of the US HV transmission network assets
# Author: Dennies Bor
# Description: draws transmission lines coloured by voltage class, substations
#              as red dots, and tower nodes as near-pixel grey dots.
#              Reads data/network/{lines,subs,nodes}.parquet.
#              Writes figures/network_assets.{pdf,png}.

from __future__ import annotations

import sys

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from configs import FIGURE_DIR, WGS84, apply_style, get_logger
from utils import load_lines, load_nodes, load_subs

log = get_logger("viz_network_assets")

PROJ   = ccrs.LambertConformal(central_longitude=-97, central_latitude=38)
PC     = ccrs.PlateCarree()
EXTENT = [-120, -75, 23, 50]

VOLTAGE_LEVELS = [161, 230, 345, 500, 765]
VOLTAGE_COLORS = ["#bcbddc", "#807dba", "#2ca25f", "#DAA520", "#8b0000"]
VOLTAGE_WIDTHS = [0.3,       0.4,       0.6,       0.8,       1.2]

_COLOR_MAP = dict(zip(VOLTAGE_LEVELS, VOLTAGE_COLORS))
_WIDTH_MAP = dict(zip(VOLTAGE_LEVELS, VOLTAGE_WIDTHS))


def main() -> int:
    apply_style()

    subs  = load_subs().to_crs(WGS84)
    lines = load_lines().to_crs(WGS84)
    nodes = load_nodes().to_crs(WGS84)

    towers = nodes[nodes["node_type"] == "tower"].sample(frac=1e-4, random_state=42)
    log.info("lines: %d  subs: %d  towers (sampled): %d", len(lines), len(subs), len(towers))

    fig = plt.figure(figsize=(8, 6), facecolor="white")
    ax  = fig.add_subplot(1, 1, 1, projection=PROJ)
    ax.set_extent(EXTENT, crs=PC)
    ax.set_rasterization_zorder(5.5)

    ax.add_feature(cfeature.LAND,      facecolor="#f5f5f5", zorder=0)
    ax.add_feature(cfeature.OCEAN,     facecolor="#e6f2ff", zorder=0)
    ax.add_feature(cfeature.LAKES,     facecolor="#e6f2ff", zorder=0)
    ax.add_feature(cfeature.STATES,    edgecolor="gray",    linewidth=0.25, zorder=1)
    ax.add_feature(cfeature.BORDERS,   edgecolor="black",   linewidth=0.5,  zorder=1)
    ax.add_feature(cfeature.COASTLINE, edgecolor="black",   linewidth=0.4,  zorder=1)

    # transmission lines coloured and weighted by voltage class
    valid_lines = lines.dropna(subset=["geometry"])
    line_segs   = [list(g.coords) for g in valid_lines.geometry]
    line_colors = [_COLOR_MAP.get(v, "#aaaaaa") for v in valid_lines["V"]]
    line_widths = [_WIDTH_MAP.get(v, 0.3)       for v in valid_lines["V"]]

    ax.add_collection(LineCollection(
        line_segs, linewidths=line_widths, colors=line_colors,
        alpha=0.6, transform=PC, zorder=2, rasterized=True,
    ))

    # tower nodes — near-pixel dots to show network density
    ax.scatter(
        towers.geometry.x, towers.geometry.y,
        s=0.4, c="#555555", alpha=0.25, linewidths=0,
        transform=PC, zorder=3, rasterized=True,
    )

    # substations
    ax.scatter(
        subs.geometry.x, subs.geometry.y,
        s=4, c="red", alpha=0.55, linewidths=0,
        transform=PC, zorder=4, rasterized=True,
    )

    # title
    ax.text(0.0, 1.08, "Transmission network assets, contiguous United States",
            fontsize=11, fontweight="bold", transform=ax.transAxes,
            ha="left", va="bottom")
    ax.text(0.0, 1.02, r"HIFLD lines ($\geq$161 kV) · OSM substations · tower nodes",
            fontsize=9, style="italic", transform=ax.transAxes,
            ha="left", va="bottom")

    # asset legend (lower right)
    asset_handles = [
        Line2D([0], [0], marker="o", ls="None", color="red",
               markersize=4, alpha=0.6, label="Substations"),
        Line2D([0], [0], marker="o", ls="None", color="#555555",
               markersize=2, alpha=0.5, label="Towers"),
    ]
    leg_assets = ax.legend(
        handles=asset_handles, loc="lower right",
        frameon=False, fontsize=8,
    )
    ax.add_artist(leg_assets)

    # voltage legend (lower left)
    volt_handles = [
        Line2D([0], [0], color=_COLOR_MAP[v],
               linewidth=max(_WIDTH_MAP[v], 1.0), alpha=0.8, label=f"{v} kV")
        for v in VOLTAGE_LEVELS
    ]
    ax.legend(
        handles=volt_handles, loc="lower left",
        frameon=False, fontsize=8,
        title="Transmission lines", title_fontsize=7.5,
    )

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    pdf_out = FIGURE_DIR / "network_assets.pdf"
    png_out = FIGURE_DIR / "network_assets.png"
    fig.savefig(pdf_out, bbox_inches="tight", facecolor="white")
    fig.savefig(png_out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    log.info("wrote %s, %s", pdf_out.name, png_out.name)
    return 0


def cli() -> None:
    sys.exit(main())


if __name__ == "__main__":
    cli()
