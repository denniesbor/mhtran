# viz/io_sector_loss_dodged.py
# Role: dodged horizontal bar chart of direct and indirect economic losses by sector
# Author: Dennies Bor
# Description: reads data/hotspots/{io_sector,io_scalars}.parquet and plots
#              5 hazard panels with direct and indirect output loss as side-by-side
#              (dodged) bars per economic sector on a symlog x-axis (xlim 100K).
#              Writes figures/io_sector_loss_dodged.{pdf,png}.

from __future__ import annotations

import sys

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from configs import FIGURE_DIR, HOTSPOTS_DIR, apply_style, get_logger

log = get_logger("viz_io_sector_loss_dodged")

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

SECTORS     = list(SECTOR_LABELS.keys())
PANEL_LABELS = list("abcdef")

C_DIRECT   = "#2166AC"
C_INDIRECT = "#92C5DE"

LINTHRESH = 10
XMAX      = 100_000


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

    # Shared y-axis requires one sector order across all panels.
    # Use aggregate total losses across the active hazards so the largest sectors
    # appear toward the top of every panel.
    sector_order = (
        sector_df[sector_df["hazard"].isin(active_ranked)]
        .groupby("sector")["total"]
        .sum()
        .reindex(SECTORS)
        .fillna(0)
        .sort_values(ascending=True)
        .index.tolist()
    )
    ylabels = [SECTOR_LABELS[s] for s in sector_order]

    fig, axes = plt.subplots(
        3, 2,
        figsize=(8, 9.5),
        facecolor="white",
        sharex=True,
        sharey=True,
    )
    axes = axes.ravel()

    bh  = 0.35
    gap = 0.06

    for ax in axes:
        ax.set_aspect("auto")
        ax.set_xscale("symlog", linthresh=LINTHRESH, linscale=0.5)
        ax.set_xlim(0, XMAX)
        ax.set_xticks([0, 10, 100, 1_000, 10_000, 100_000])
        ax.set_xticklabels(["0", "10", "100", "1K", "10K", "100K"])

    for idx, (h, ax) in enumerate(zip(active_ranked, axes)):
        row, col = divmod(idx, 2)

        hdf = (
            sector_df[sector_df["hazard"] == h]
            .set_index("sector")
            .reindex(sector_order)
            .fillna(0)
        )

        direct   = hdf["direct"].values
        total_x  = hdf["total"].values
        indirect = total_x - direct

        n = len(sector_order)
        y = np.arange(n)

        y_d   = y - (bh / 2 + gap / 2)
        y_ind = y + (bh / 2 + gap / 2)

        ax.barh(y_d,   direct,   height=bh, color=C_DIRECT,   alpha=0.92)
        ax.barh(y_ind, indirect, height=bh, color=C_INDIRECT, alpha=0.92)

        for yi in y:
            ax.axhline(yi, color="gray", linewidth=0.3, alpha=0.3, zorder=0)

        for i, (d, ind, t) in enumerate(zip(direct, indirect, total_x)):
            right = max(d, ind)
            if right > 0:
                ax.text(
                    max(right * 1.08, right + 1),
                    i,
                    f"${t:,.0f}M",
                    va="center",
                    ha="left",
                    fontsize=7.2,
                    color="#333333",
                )

        ax.set_yticks(y)

        # Sector labels only on the left column.
        if col == 0:
            ax.set_yticklabels(ylabels, fontsize=8.5)
        else:
            ax.tick_params(axis="y", labelleft=False)

        # X tick labels only on the bottom row.
        if row == 2:
            ax.set_xlabel("Output loss ($M/day)", fontsize=10.5)
        else:
            ax.tick_params(axis="x", labelbottom=False)

        ax.set_ylim(-0.5, n - 0.5)
        ax.tick_params(left=False, labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(True)
        ax.spines["left"].set_linewidth(0.8)
        ax.grid(True, axis="x", linestyle=":", linewidth=0.6, alpha=0.5)

        ax.text(
            0.0,
            1.03,
            f"({PANEL_LABELS[idx]}) {HAZARD_TITLES[h]}",
            fontsize=10.2,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
        )

        r = scalars.loc[h] if h in scalars.index else {}
        direct_tot   = direct.sum()
        indirect_tot = indirect.sum()
        total_tot    = total_x.sum()
        pop_m        = r.get("pop_affected", 0) / 1e6
        n_subs       = int(r.get("n_affected", 0))

        ann = (
            f"Sub:    {n_subs:,}\n"
            f"Pop:    {pop_m:.2f}M\n"
            f"D.Imp:  ${direct_tot:,.0f}M\n"
            f"I.Imp:  ${indirect_tot:,.0f}M\n"
            f"Total:  ${total_tot:,.0f}M"
        )

        # Put the summary inside each panel so the 3x2 layout stays compact.
        ax.text(
            0.8,
            0.08,
            ann,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=7.5,
            bbox=dict(
                facecolor="white",
                edgecolor="none",
                alpha=0.75,
                boxstyle="round,pad=0.25",
            ),
        )

    # Hide any unused axes, just in case ACTIVE changes later.
    for ax in axes[len(active_ranked):]:
        ax.set_visible(False)

    handles = [
        mpatches.Patch(color=C_DIRECT,   alpha=0.92, label="Direct"),
        mpatches.Patch(color=C_INDIRECT, alpha=0.92, label="Indirect"),
    ]

    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        frameon=False,
        fontsize=9,
        ncol=2,
        handlelength=1.2,
        handletextpad=0.5,
        columnspacing=1.2,
    )

    plt.tight_layout(h_pad=1.4, w_pad=0.8, rect=[0, 0.04, 1, 1])

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    pdf_out = FIGURE_DIR / "io_sector_loss_dodged.pdf"
    png_out = FIGURE_DIR / "io_sector_loss_dodged.png"
    plt.savefig(pdf_out, bbox_inches="tight", facecolor="white")
    plt.savefig(png_out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    log.info("wrote %s, %s", pdf_out.name, png_out.name)
    log.info("")
    log.info("=" * 95)
    log.info("  SECTORAL LOSS BREAKDOWN (top 5 sectors per hazard, $M/day)")
    log.info("=" * 95)
    log.info("  %-30s %-26s %12s %12s %12s",
            "Hazard", "Sector", "Direct", "Indirect", "Total")
    log.info("  " + "-" * 93)

    for h in active_ranked:
        hdf = (
            sector_df[sector_df["hazard"] == h]
            .set_index("sector")
            .reindex(SECTORS)
            .fillna(0)
            .copy()
        )
        hdf["indirect"] = hdf["total"] - hdf["direct"]
        hdf_sorted = hdf.sort_values("total", ascending=False)

        htitle = HAZARD_TITLES.get(h, h)
        for sec, row in hdf_sorted.head(5).iterrows():
            log.info("  %-30s %-26s %12.1f %12.1f %12.1f",
                    htitle, SECTOR_LABELS.get(sec, sec),
                    row["direct"], row["indirect"], row["total"])
        log.info("")

    log.info("=" * 95)

    return 0


if __name__ == "__main__":
    sys.exit(main())
