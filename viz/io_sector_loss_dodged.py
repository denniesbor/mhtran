# viz/io_sector_loss_dodged.py
# Role: dodged horizontal bar chart of direct and indirect economic losses by sector
# Author: Dennies Bor
# Description: reads data/hotspots/{io_sector,io_scalars}.parquet and plots
#              six hazard panels with direct and indirect output loss as side-by-side
#              (dodged) bars per economic sector on a symlog x-axis (xlim 100K).
#              Writes figures/io_sector_loss_dodged.{pdf,png}.

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from configs import FIGURE_DIR
from configs import FULL_WIDTH
from configs import HOTSPOTS_DIR
from configs import apply_style
from configs import figure_legend
from configs import get_logger
from configs import panel_label
from configs import save_figure
from utils import get_hazard_contract
from viz.io_sector_loss import ACTIVE
from viz.io_sector_loss import C_DIRECT
from viz.io_sector_loss import C_INDIRECT
from viz.io_sector_loss import SECTOR_LABELS
from viz.io_sector_loss import SECTORS
from viz.io_sector_loss import _load_results

log = get_logger("viz_io_sector_loss_dodged")

PANEL_LABELS = list("abcdef")

LINTHRESH = 10
XMAX      = 100_000


def _economic_legend(fig, *, incomplete_panels: list[str]) -> None:
    handles = [
        mpatches.Patch(color=C_DIRECT, alpha=0.92, label="Direct"),
        mpatches.Patch(color=C_INDIRECT, alpha=0.92, label="Indirect"),
    ]
    legend = figure_legend(fig, handles)
    if incomplete_panels:
        labels = [f"({letter})" for letter in incomplete_panels]
        if len(labels) == 1:
            subject = f"Panel {labels[0]} excludes"
        else:
            subject = f"Panels {', '.join(labels[:-1])} and {labels[-1]} exclude"
        legend.set_title(f"{subject} substations without population estimates", prop={"size": 10})


def main(*, model_dir: Path | None = None, output_dir: Path | None = None) -> int:
    model_dir = HOTSPOTS_DIR if model_dir is None else Path(model_dir)
    figure_dir = FIGURE_DIR if output_dir is None else Path(output_dir)
    apply_style()
    sector_df, scalars = _load_results(model_dir)
    active_ranked = [hazard for hazard in ACTIVE if hazard in scalars.index]

    # Shared y-axis requires one sector order across all panels.
    # Use aggregate total losses across the active hazards so the largest sectors
    # appear toward the top of every panel.
    sector_order = (
        sector_df[sector_df["hazard"].isin(active_ranked)]
        .groupby("sector")["total_loss_usd_millions_per_day"]
        .sum()
        .reindex(SECTORS)
        .sort_values(ascending=True)
        .index.tolist()
    )
    ylabels = [SECTOR_LABELS[s] for s in sector_order]

    fig, axes = plt.subplots(
        3, 2,
        figsize=(FULL_WIDTH, 7.4),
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

    incomplete_panels = []
    for idx, (h, ax) in enumerate(zip(active_ranked, axes)):
        row, col = divmod(idx, 2)

        hdf = (
            sector_df[sector_df["hazard"] == h]
            .set_index("sector")
            .reindex(sector_order)
        )
        if hdf[["direct_loss_usd_millions_per_day", "total_loss_usd_millions_per_day"]].isna().any().any():
            raise ValueError(f"{model_dir}: missing sectors for {h}")

        direct = hdf["direct_loss_usd_millions_per_day"].values
        total_x = hdf["total_loss_usd_millions_per_day"].values
        indirect = total_x - direct

        n = len(sector_order)
        y = np.arange(n)

        y_d   = y - (bh / 2 + gap / 2)
        y_ind = y + (bh / 2 + gap / 2)

        ax.barh(y_d,   direct,   height=bh, color=C_DIRECT,   alpha=0.92)
        ax.barh(y_ind, indirect, height=bh, color=C_INDIRECT, alpha=0.92)

        for yi in y:
            ax.axhline(yi, color="gray", linewidth=0.3, alpha=0.3, zorder=0)

        ax.set_yticks(y)

        # Sector labels only on the left column.
        if col == 0:
            ax.set_yticklabels(ylabels, fontsize=9)
        else:
            ax.tick_params(axis="y", labelleft=False)

        ax.set_xlabel("Output loss [million USD/day]", fontsize=10)
        ax.tick_params(axis="x", labelbottom=True)

        ax.set_ylim(-0.5, n - 0.5)
        ax.tick_params(left=False, labelsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(True)
        ax.spines["left"].set_linewidth(0.8)
        ax.grid(True, axis="x", linestyle=":", linewidth=0.6, alpha=0.5)

        if not scalars.loc[h, "population_estimate_complete"]:
            incomplete_panels.append(PANEL_LABELS[idx])
        title = textwrap.fill(get_hazard_contract(h).display_name, width=28)
        panel_label(ax, f"({PANEL_LABELS[idx]}) {title}")

    # ACTIVE may contain fewer hazards than the fixed panel grid.
    for ax in axes[len(active_ranked):]:
        ax.set_visible(False)

    _economic_legend(fig, incomplete_panels=incomplete_panels)
    fig.tight_layout(h_pad=2.2, w_pad=0.8, rect=(0, 0.09, 1, 1))
    pdf_out, png_out = save_figure(fig, figure_dir / "io_sector_loss_dodged")

    log.info("wrote %s, %s", pdf_out.name, png_out.name)

    return 0


if __name__ == "__main__":
    sys.exit(main())
