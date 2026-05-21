# viz/io_sector_loss.py
# Role: stacked horizontal bar chart of direct and indirect economic losses by sector
# Author: Dennies Bor
# Description: reads data/hotspots/{io_sector,io_scalars}.parquet and plots
#              4 hazard panels with direct (dark) + indirect (light) output loss
#              per economic sector.
#              Writes figures/io_sector_loss.{pdf,png}.

from __future__ import annotations

import sys

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from configs import FIGURE_DIR, HOTSPOTS_DIR, apply_style, get_logger

log = get_logger("viz_io_sector_loss")

ACTIVE = ["fzg", "earthquake", "flood", "landslide", "tornado", 'geomag']

HAZARD_TITLES = {
    "fzg":        "Freezing rain + wind gust (50-yr RP)",
    "earthquake": "Earthquake (475-yr RP)",
    "flood":      "Flood (100-yr RP)",
    "landslide":  "Landslide (USGS susceptibility)",
    "tornado":    "Tornado (EF2+/yr, 1996-2024)",
    "geomag":     "Geomagnetic storm (100-yr RP)",
}

SECTOR_LABELS = {
    "AGR":          "Agriculture",
    "MINING":       "Mining",
    "UTIL_CONST":   "Utilities & Construction",
    "MANUF":        "Manufacturing",
    "TRADE_TRANSP": "Trade & Transport",
    "INFO":         "Information",
    "FIRE":         "Finance & Real Estate",
    "PROF_OTHER":   "Professional Services",
    "EDUC_ENT":     "Education & Entertainment",
    "G":            "Government",
}

SECTORS = list(SECTOR_LABELS.keys())
PANEL_LABELS = list("abcdef")

C_DIRECT   = "#2166AC"
C_INDIRECT = "#92C5DE"


def main() -> int:
    apply_style()

    for name in ("io_sector.parquet", "io_scalars.parquet"):
        if not (HOTSPOTS_DIR / name).exists():
            raise FileNotFoundError(f"{name} missing -- run scripts/econ.py first")

    sector_df = pd.read_parquet(HOTSPOTS_DIR / "io_sector.parquet")
    scalars   = pd.read_parquet(HOTSPOTS_DIR / "io_scalars.parquet").set_index("hazard")

    active_ranked = (
        scalars.loc[scalars.index.isin(ACTIVE), "total_loss"]
        .sort_values(ascending=False)
        .index.tolist()
    )

    xmax = (
        sector_df[sector_df["hazard"].isin(active_ranked)]
        .groupby(["hazard", "sector"])["total"]
        .sum()
        .max()
    ) * 1.05

    fig, axes = plt.subplots(6, 1, figsize=(8, 12), facecolor="white", sharex=True)

    for idx, (h, ax) in enumerate(zip(active_ranked, axes)):
        hdf = (
            sector_df[sector_df["hazard"] == h]
            .set_index("sector")
            .reindex(SECTORS)
            .fillna(0)
        )

        direct   = hdf["direct"].values
        total_x  = hdf["total"].values
        indirect = total_x - direct

        n    = len(SECTORS)
        y    = np.arange(n)
        bh   = 0.62
        order = np.argsort(total_x)

        direct_o   = direct[order]
        indirect_o = indirect[order]
        total_o    = total_x[order]
        ylabels    = [SECTOR_LABELS[SECTORS[i]] for i in order]

        ax.barh(y, direct_o,   height=bh, color=C_DIRECT,   alpha=0.92)
        ax.barh(y, indirect_o, height=bh, color=C_INDIRECT, alpha=0.92, left=direct_o)

        for yi in y:
            ax.axhline(yi, color="gray", linewidth=0.3, alpha=0.3, zorder=0)

        for i, t in enumerate(total_o):
            if t > 0:
                ax.text(t + xmax * 0.01, i, f"${t:,.0f}M",
                        va="center", ha="left", fontsize=8, color="#333333")

        ax.set_yticks(y)
        ax.set_yticklabels(ylabels, fontsize=9)
        ax.set_xlim(0, xmax)
        ax.set_ylim(-0.5, n - 0.5)
        ax.tick_params(left=False, labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(True)
        ax.spines["left"].set_linewidth(0.8)
        # ax.spines["bottom"].set_visible(idx == len(active_ranked) - 1)
        ax.grid(True, axis="x", linestyle=":", linewidth=0.6, alpha=0.5)

        ax.text(0.0, 1.04, f"({PANEL_LABELS[idx]}) {HAZARD_TITLES[h]}",
                fontsize=11, transform=ax.transAxes, ha="left", va="bottom")

        r = scalars.loc[h] if h in scalars.index else {}
        direct_tot   = direct_o.sum()
        indirect_tot = indirect_o.sum()
        total_tot    = total_o.sum()
        pop_m        = r.get("pop_affected", 0) / 1e6
        n_subs       = int(r.get("n_affected", 0))

        ann = (
            f"Sub:    {n_subs:,}\n"
            f"Pop:    {pop_m:.2f}M\n"
            f"D.Imp:  ${direct_tot:,.0f}M\n"
            f"I.Imp:  ${indirect_tot:,.0f}M\n"
            f"Total:  ${total_tot:,.0f}M"
        )
        ax.text(1.02, 0.5, ann,
                transform=ax.transAxes, ha="left", va="center",
                fontsize=8)

        if idx == 0:
            ax.legend(
                handles=[
                    mpatches.Patch(color=C_DIRECT,   alpha=0.92, label="Direct"),
                    mpatches.Patch(color=C_INDIRECT, alpha=0.92, label="Indirect"),
                ],
                loc="center left", bbox_to_anchor=(1.02, 0.1),
                frameon=False, fontsize=8.5,
                handlelength=1.0, handletextpad=0.4,
                labelspacing=0.3, borderpad=0,
            )

    axes[-1].set_xlabel("Output loss ($M/day)", fontsize=11)

    plt.tight_layout(h_pad=1.6, rect=[0, 0, 0.86, 1])

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    pdf_out = FIGURE_DIR / "io_sector_loss.pdf"
    png_out = FIGURE_DIR / "io_sector_loss.png"
    plt.savefig(pdf_out, bbox_inches="tight", facecolor="white")
    plt.savefig(png_out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    log.info("wrote %s, %s", pdf_out.name, png_out.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
