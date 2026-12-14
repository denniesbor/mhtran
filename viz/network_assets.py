# Role: national transmission network map and hazard risk framework
# Author: Dennies Bor
# Description: draws network coverage and the exposure, damage and economic workflow.

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.geoaxes import GeoAxes
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from matplotlib.patches import Rectangle
from matplotlib.path import Path as PlotPath

from configs import COLORS
from configs import FIGURE_DIR
from configs import FULL_WIDTH
from configs import WGS84
from configs import apply_style
from configs import figure_legend
from configs import get_logger
from configs import panel_label
from configs import save_figure
from utils import load_lines
from utils import load_nodes
from utils import load_subs
from utils import HAZARD_REGISTRY
from utils import ResultKind

log = get_logger("viz_network_assets")

PROJ   = ccrs.LambertConformal(central_longitude=-97, central_latitude=38)
PC     = ccrs.PlateCarree()
EXTENT = [-125, -66, 24, 50]

# Two-tier line classification (reviewer suggestion: 345 kV is the key threshold)
LINE_LO_COLOR = COLORS["gray"]
LINE_HI_COLOR = COLORS["blue"]
LINE_LO_WIDTH = 0.25
LINE_HI_WIDTH = 0.70

# Substation type categories and symbols (adapted from C-SWIM create_tl_sub_visualization)
SS_TYPE_MAP = {
    "transmission":        "transmission",
    "subtransmission":     "transmission",
    "distribution":        "distribution",
    "minor_distribution":  "distribution",
    "industrial":          "distribution",
    "transformer":         "distribution",
    "generation":          "generation",
    "generator":           "generation",
    "collector":           "generation",
    "switching":           "switching",
    "switchyard":          "switching",
    "converter":           "switching",
    "compensation":        "switching",
    "transition":          "switching",
    "capacitor":           "switching",
}

SS_STYLE = {
    "transmission": dict(marker="s", color="#56B4E9", size=5, label="Transmission substations"),
    "generation":   dict(marker="^", color="#D55E00", size=5, label="Generation substations"),
}


def _cat(ss_type):
    return SS_TYPE_MAP.get(ss_type, "unknown")


def _segs_by_voltage(lines):
    """Split line geometries into <345 kV and >=345 kV coordinate lists."""
    valid = lines.dropna(subset=["geometry"])
    lo = [list(g.coords) for g, v in zip(valid.geometry, valid["V"]) if v < 345]
    hi = [list(g.coords) for g, v in zip(valid.geometry, valid["V"]) if v >= 345]
    return lo, hi


def _add_basemap(ax, states_lw=0.4):
    ax.set_facecolor("#F0F0F0")
    ax.add_feature(cfeature.LAND,      facecolor="#F0F0F0")
    ax.add_feature(cfeature.BORDERS,   linewidth=0.8, edgecolor="black")
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5, edgecolor="grey")
    ax.add_feature(cfeature.STATES,    linewidth=states_lw, edgecolor="darkgrey")
    ax.add_feature(cfeature.LAKES,     alpha=0.5, linewidth=0.5, edgecolor="grey")


def _draw_network(ax, lo_segs, hi_segs, towers, subs):
    """Draw lines, tower nodes and substations on a GeoAxes."""
    ax.add_collection(LineCollection(
        lo_segs, linewidths=LINE_LO_WIDTH, colors=LINE_LO_COLOR,
        alpha=0.6, transform=PC, zorder=2, rasterized=True,
    ))
    ax.add_collection(LineCollection(
        hi_segs, linewidths=LINE_HI_WIDTH, colors=LINE_HI_COLOR,
        alpha=0.85, transform=PC, zorder=3, rasterized=True,
    ))

    if len(towers):
        ax.scatter(
            towers.geometry.x, towers.geometry.y,
            s=2.0, c="#F0E442", marker="o", alpha=0.90, edgecolors="#1A1A1A", linewidths=0.15,
            transform=PC, zorder=4, rasterized=True,
        )

    for cat, style in SS_STYLE.items():
        sel = subs[subs["_cat"] == cat]
        if sel.empty:
            continue
        ax.scatter(
            sel.geometry.x, sel.geometry.y,
            s=style["size"], c=style["color"], marker=style["marker"],
            edgecolors="black", linewidths=0.4, alpha=0.85,
            transform=PC, zorder=5,
        )


def _network_panel(ax: GeoAxes, label: str) -> list[Line2D]:
    subs  = load_subs().to_crs(WGS84)
    lines = load_lines().to_crs(WGS84)
    nodes = load_nodes().to_crs(WGS84)

    towers = nodes[nodes["node_type"] == "tower"].sample(frac=1e-2, random_state=42)
    log.info("lines: %d  subs: %d  towers (sampled): %d", len(lines), len(subs), len(towers))

    subs["_cat"] = subs["SS_TYPE"].map(_cat).fillna("unknown")
    lo_segs, hi_segs = _segs_by_voltage(lines)

    ax.set_extent(EXTENT, crs=PC)
    ax.set_rasterization_zorder(5.5)
    _add_basemap(ax)
    ax.gridlines(draw_labels=False, linewidth=0.5, alpha=0.5)

    _draw_network(ax, lo_segs, hi_segs, towers, subs)

    panel_label(ax, label)

    line_handles = [
        Line2D([0], [0], color=LINE_HI_COLOR, linewidth=1.5, alpha=0.9,
               label=r"Lines $\geq$345 kV"),
        Line2D([0], [0], color=LINE_LO_COLOR, linewidth=1.0, alpha=0.8,
               label="Lines <345 kV"),
    ]
    sub_handles = [
        Line2D([0], [0], marker=style["marker"], ls="None",
               markerfacecolor=style["color"], markeredgecolor="black",
               markeredgewidth=0.4, markersize=5, alpha=0.85,
               label=style["label"])
        for style in SS_STYLE.values()
    ]
    tower_handle = [
        Line2D([0], [0], marker="o", ls="None", markerfacecolor="#F0E442", markeredgecolor="#1A1A1A",
               markersize=5, alpha=0.7, label="Tower nodes (sample)"),
    ]

    return line_handles + sub_handles + tower_handle


def main(*, output_dir: Path | None = None) -> int:
    figure_dir = FIGURE_DIR if output_dir is None else Path(output_dir)
    apply_style()
    fig, ax = plt.subplots(figsize=(FULL_WIDTH, 5.2),
                           subplot_kw={"projection": PROJ})
    handles = _network_panel(ax, "US high-voltage transmission network")
    figure_legend(fig, handles, ncol=3)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.16)
    pdf_out, png_out = save_figure(fig, figure_dir / "network_assets")

    log.info("wrote %s, %s", pdf_out.name, png_out.name)
    return 0


def _framework_card(
    ax: Axes, x: float, y: float, width: float, height: float,
    title: str, body: str, color: str,
) -> None:
    header = min(0.055, height * 0.38)
    ax.add_patch(Rectangle((x, y), width, height, facecolor="white",
                           edgecolor=to_rgba(color, 0.55), linewidth=0.85))
    ax.add_patch(Rectangle((x, y + height - header), width, header,
                           facecolor=to_rgba(color, 0.10), edgecolor="none"))
    ax.text(x + 0.014, y + height - header / 2, title,
            ha="left", va="center", fontsize=12, fontweight="bold")
    ax.text(x + 0.014, y + (height - header) / 2, body,
            ha="left", va="center", fontsize=11, linespacing=1.2)


def _framework_arrow(ax: Axes, points: list[tuple[float, float]]) -> None:
    ax.add_patch(FancyArrowPatch(path=PlotPath(points), arrowstyle="-|>",
                                mutation_scale=11, linewidth=1.0, color=COLORS["gray"]))


def _framework_choice(
    ax: Axes, x: float, y: float, width: float, label: str, color: str,
) -> None:
    ax.add_patch(Rectangle((x, y), width, 0.12, facecolor=to_rgba(color, 0.045),
                           edgecolor=to_rgba(color, 0.55), linewidth=0.85))
    ax.text(x + width / 2, y + 0.06, label, ha="center", va="center", fontsize=11,
            linespacing=1.15)


def _framework_panel(ax: Axes) -> None:
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    neutral, physical, population, economic = (
        COLORS[name] for name in ("gray", "blue", "green", "vermillion")
    )
    for x, title, body in (
        (0.015, "1  Inputs", "Hazard intensities\nEvent and exceedance rates\nTransmission assets"),
        (0.365, "2  Exposure", "Sample hazard intensity\nCombine samples along lines"),
        (0.715, "3  Asset response", "Fragility functions\nExpected damage ratio"),
    ):
        _framework_card(ax, x, 0.805, 0.27, 0.18, title, body, neutral)
    _framework_arrow(ax, [(0.285, 0.895), (0.365, 0.895)])
    _framework_arrow(ax, [(0.635, 0.895), (0.715, 0.895)])
    ax.plot([0.85, 0.85], [0.805, 0.765], color=COLORS["gray"], linewidth=1)
    ax.plot([0.27, 0.8775], [0.765, 0.765], color=COLORS["gray"], linewidth=1)
    for x in (0.27, 0.8775):
        _framework_arrow(ax, [(x, 0.765), (x, 0.73)])

    _framework_card(ax, 0.065, 0.60, 0.41, 0.13, "Asset damage [USD]",
                    r"Damage ratio $\times$ replacement cost", physical)
    _framework_card(ax, 0.535, 0.55, 0.215, 0.18, "Population data",
                    "ZCTA population\nLand-cover mask\nVoronoi service areas", neutral)
    _framework_card(ax, 0.77, 0.55, 0.215, 0.18, "Disruption",
                    "Failed assets and\nconnected substations\nGeomagnetic failure\nprobabilities", population)

    ax.plot([0.065, 0.025, 0.025], [0.665, 0.665, 0.125], color=COLORS["gray"], linewidth=1)
    for y, title, kind in (
        (0.43, "Expected daily damage [USD/day]", ResultKind.FULL_AAL),
        (0.245, "Annualized proxies [USD/year]", ResultKind.ANNUALIZED_PROXY),
        (0.06, "Scenario damage [USD]", ResultKind.SCENARIO_DAMAGE),
    ):
        names = ", ".join(contract.display_name for hazard, contract in HAZARD_REGISTRY.items()
                          if contract.result_kind == kind and hazard != "geomag_250yr")
        body = textwrap.fill(names, width=39, break_long_words=False, break_on_hyphens=False)
        if kind == ResultKind.FULL_AAL:
            body += "\nIntegrate damage over exceedance rates"
        _framework_card(ax, 0.065, y, 0.41, 0.13, title, body, physical)
        _framework_arrow(ax, [(0.025, y + 0.065), (0.065, y + 0.065)])

    ax.add_patch(Rectangle((0.535, 0.06), 0.45, 0.43, facecolor="white",
                           edgecolor=to_rgba(population, 0.55), linewidth=0.85))
    ax.add_patch(Rectangle((0.535, 0.435), 0.45, 0.055,
                           facecolor=to_rgba(population, 0.10), edgecolor="none"))
    ax.text(0.55, 0.4625, "Affected population and output loss", ha="left", va="center",
            fontsize=11.5, fontweight="bold")
    for x in (0.6425, 0.8775):
        _framework_arrow(ax, [(x, 0.55), (x, 0.49)])
    for y, allocation in ((0.29, "Area\nallocation"), (0.13, "Developed land\nallocation")):
        _framework_choice(ax, 0.55, y, 0.15, allocation, population)
        _framework_choice(ax, 0.72, y, 0.11, "Affected\npopulation\n[people]", population)
        _framework_choice(ax, 0.855, y, 0.115, "Output loss\n[USD/day]", economic)
        _framework_arrow(ax, [(0.70, y + 0.06), (0.72, y + 0.06)])
        _framework_arrow(ax, [(0.83, y + 0.06), (0.855, y + 0.06)])
    ax.text(0.55, 0.085, "Direct and indirect losses (Leontief model)", ha="left", va="center",
            fontsize=11)


def framework(*, output_dir: Path | None = None) -> int:
    """Draw the exposure, damage, population and economic calculations."""
    figure_dir = FIGURE_DIR if output_dir is None else Path(output_dir)
    apply_style()
    fig = plt.figure(figsize=(FULL_WIDTH, 6.8))
    workflow = fig.add_axes([0.02, 0.02, 0.96, 0.96])
    _framework_panel(workflow)
    pdf, png = save_figure(fig, figure_dir / "mh_framework")
    log.info("wrote %s, %s", pdf.name, png.name)
    return 0


def cli() -> None:
    sys.exit(main())


if __name__ == "__main__":
    cli()
