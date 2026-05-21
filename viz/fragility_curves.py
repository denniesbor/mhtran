# viz/fragility_curves.py
# Role: fragility curve figure for HV substations across 8 hazards
# Author: Dennies Bor
# Description: plots P(DS >= ds | IM) vs IM for sub_hv fragility parameters
#              (PNNL-33587 / literature); writes figures/fragility_curves.{pdf,png}.

from __future__ import annotations

import sys

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

from configs import FIGURE_DIR, apply_style, get_logger
from utils import FRAGILITY

log = get_logger("viz_fragility_curves")

DS_COLORS = {
    "Slight":    "#92C5DE",
    "Moderate":  "#4393C3",
    "Extensive": "#2166AC",
    "Complete":  "#053061",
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


def main() -> int:
    apply_style()

    fig, axes = plt.subplots(4, 2, figsize=(7.5, 10), facecolor="white")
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
            color = DS_COLORS.get(ds, "#053061")
            y = norm.cdf(np.log(np.maximum(x, 1e-9) / frag["theta"][i]) / frag["beta"][i])
            ax.plot(x, y, color=color, linewidth=1.2, label=ds)
            ax.axvline(frag["theta"][i], color=color, linewidth=0.6,
                       linestyle="--", alpha=0.4)

        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(0, 1.02)
        ax.set_xlabel(im_label, fontsize=9)
        ax.set_ylabel(r"P(DS $\geq$ ds | IM)", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.7)

        ax.text(0.0, 1.08, f"({PANEL_LABELS[idx]}) {hazard_name}",
                fontsize=11, transform=ax.transAxes, ha="left", va="bottom")
        # ax.text(0.0, 1.02, "Substations $>$345 kV",
        #         fontsize=9, transform=ax.transAxes, ha="left", va="bottom")

        ax.legend(loc="lower right", frameon=False,
                  fontsize=8, handlelength=1.8, labelspacing=0.3)

    plt.tight_layout(h_pad=1.4, w_pad=1.0)

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    pdf_out = FIGURE_DIR / "fragility_curves.pdf"
    png_out = FIGURE_DIR / "fragility_curves.png"
    plt.savefig(pdf_out, bbox_inches="tight", facecolor="white")
    plt.savefig(png_out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    log.info("wrote %s, %s", pdf_out.name, png_out.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
