# viz/fragility_curves.py
# Role: fragility curve figure for HV substations across 8 hazards
# Author: Dennies Bor
# Description: plots P(DS >= ds | IM) vs IM for sub_hv fragility parameters
#              (PNNL-33587 / literature); writes figures/fragility_curves.{pdf,png}.

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from matplotlib.lines import Line2D

from configs import FIGURE_DIR
from configs import FULL_WIDTH
from configs import ORDERED_COLORS
from configs import apply_style
from configs import figure_legend
from configs import get_logger
from configs import panel_label
from configs import save_figure
from utils import FRAGILITY

log = get_logger("viz_fragility_curves")

DS_COLORS = {
    "Slight": ORDERED_COLORS[0],
    "Moderate": ORDERED_COLORS[1],
    "Extensive": ORDERED_COLORS[2],
    "Complete": ORDERED_COLORS[3],
}

HAZARDS = [
    ("earthquake", "Earthquake",             "PGA (g)",                     np.linspace(0.01, 1.5,   300)),
    ("flood",      "Riverine flood",          "Flood depth (m)",             np.linspace(0.01, 6.0,   300)),
    ("wind",       "Tropical cyclone wind",   "Wind speed (m/s)",            np.linspace(10,   75,    300)),
    ("tornado",    "Tornado",                 "Wind speed (m/s)",            np.linspace(30,   110,   300)),
    ("wildfire",   "Wildfire",                "Wildfire hazard potential",   np.linspace(0,    18000, 300)),
    ("hail",       "Hail",                    "Hail diameter (in)",          np.linspace(0,    5,     300)),
    ("lightning",  "Lightning",               "Flash rate (flashes/km2/yr)", np.linspace(0,    30,    300)),
    ("landslide",  "Landslide",               "Susceptibility index (0-81)", np.linspace(0,    81,    300)),
]

PANEL_LABELS = list("abcdefgh")


def main(*, output_dir: Path | None = None) -> int:
    figure_dir = FIGURE_DIR if output_dir is None else Path(output_dir)
    apply_style()

    fig, axes = plt.subplots(4, 2, figsize=(FULL_WIDTH, 7.8), facecolor="white")
    axes = axes.flatten()
    
    for ax in axes:
        ax.set_aspect("auto")

    for idx, (hazard_key, hazard_name, im_label, x) in enumerate(HAZARDS):
        ax   = axes[idx]
        frag = FRAGILITY.get(("sub_hv", hazard_key))

        if frag is None or frag.get("type") == "lookup":
            ax.set_visible(False)
            continue

        for i, ds in enumerate(frag["states"]):
            color = DS_COLORS[ds]
            y = norm.cdf(np.log(np.maximum(x, 1e-9) / frag["theta"][i]) / frag["beta"][i])
            ax.plot(x, y, color=color, linewidth=1.2, label=ds)
            ax.axvline(frag["theta"][i], color=color, linewidth=0.6,
                       linestyle="--", alpha=0.4)

        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(0, 1.02)
        ax.set_xlabel(im_label.replace("(", "[").replace(")", "]"), fontsize=10)
        ax.set_ylabel(r"P(DS $\geq$ ds | IM)", fontsize=10)
        ax.tick_params(labelsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.7)

        panel_label(ax, f"({PANEL_LABELS[idx]}) {hazard_name}")

    handles = [Line2D([], [], color=color, label=state) for state, color in DS_COLORS.items()]
    handles.append(Line2D([], [], color="gray", ls="--", label="Median capacity"))
    figure_legend(fig, handles, ncol=3)
    fig.tight_layout(h_pad=1.6, w_pad=0.8, rect=(0, 0.07, 1, 1))
    pdf_out, png_out = save_figure(fig, figure_dir / "fragility_curves")

    log.info("wrote %s, %s", pdf_out.name, png_out.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
