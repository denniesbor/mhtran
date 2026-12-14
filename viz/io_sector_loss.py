# viz/io_sector_loss.py
# Role: stacked horizontal bar chart of direct and indirect economic losses by sector
# Author: Dennies Bor
# Description: reads data/hotspots/{io_sector,io_scalars}.parquet and plots
#              4 hazard panels with direct (dark) + indirect (light) output loss
#              per economic sector.
#              Writes figures/io_sector_loss.{pdf,png}.

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from configs import COLORS
from configs import FIGURE_DIR
from configs import FULL_WIDTH
from configs import HOTSPOTS_DIR
from configs import apply_style
from configs import figure_legend
from configs import get_logger
from configs import panel_label
from configs import save_figure
from utils import get_hazard_contract

log = get_logger("viz_io_sector_loss")

ACTIVE = ["fzg", "earthquake", "flood", "landslide", "tornado", "geomag"]

def _hazard_title(hazard: str, estimate_label: str | None = None) -> str:
    contract = get_hazard_contract(hazard)
    suffix = "\nCovered subtotal" if estimate_label == "Covered subtotal" else ""
    return f"{contract.display_name}\nScenario economic loss{suffix}"


def _load_results(model_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    for name in ("io_sector.parquet", "io_scalars.parquet"):
        if not (model_dir / name).is_file():
            raise FileNotFoundError(model_dir / name)
    sectors = pd.read_parquet(model_dir / "io_sector.parquet")
    scalars = pd.read_parquet(model_dir / "io_scalars.parquet")
    if scalars["hazard"].duplicated().any():
        raise ValueError(f"{model_dir}: duplicate economic hazard IDs")
    if "population_estimate_complete" not in scalars:
        raise ValueError(f"{model_dir}: economics must declare population estimate coverage")
    flags = scalars["population_estimate_complete"]
    if flags.isna().any() or not pd.api.types.is_bool_dtype(flags.dtype):
        raise ValueError(f"{model_dir}: invalid population estimate coverage flags")
    scalars = scalars.set_index("hazard")
    scalars["estimate_label"] = np.where(flags.to_numpy(), "Complete estimate", "Covered subtotal")
    sector_complete = sectors["hazard"].map(scalars["population_estimate_complete"])
    if sector_complete.isna().any():
        raise ValueError(f"{model_dir}: sector rows contain unknown hazard IDs")
    columns = ("direct_loss_usd_millions_per_day", "total_loss_usd_millions_per_day")
    for frame, complete, names in (
        (scalars, scalars["population_estimate_complete"], (*columns, "pop_affected_people")),
        (sectors, sector_complete, columns),
    ):
        for name in names:
            covered = f"covered_{name}"
            if name not in frame or covered not in frame:
                raise ValueError(f"{model_dir}: missing economic field {name} or {covered}")
            frame[name] = frame[name].where(complete, frame[covered])
            values = frame[name].to_numpy(float)
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError(f"{model_dir}: unavailable or invalid plotted values in {name}")
    return sectors, scalars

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

C_DIRECT = COLORS["blue"]
C_INDIRECT = COLORS["vermillion"]


def _panel_name(hazard: str, estimate_label: str) -> str:
    suffix = "*" if estimate_label == "Covered subtotal" else ""
    return f"{get_hazard_contract(hazard).display_name}{suffix}"


def main(*, model_dir: Path | None = None, output_dir: Path | None = None) -> int:
    model_dir = HOTSPOTS_DIR if model_dir is None else Path(model_dir)
    figure_dir = FIGURE_DIR if output_dir is None else Path(output_dir)
    apply_style()
    sector_df, scalars = _load_results(model_dir)
    active_ranked = [hazard for hazard in ACTIVE if hazard in scalars.index]

    xmax = (
        sector_df[sector_df["hazard"].isin(active_ranked)]
        .groupby(["hazard", "sector"])[
            "total_loss_usd_millions_per_day"
        ]
        .sum()
        .max()
    ) * 1.05

    fig, axes = plt.subplots(6, 1, figsize=(FULL_WIDTH, 12), facecolor="white", sharex=True)

    for idx, (h, ax) in enumerate(zip(active_ranked, axes)):
        hdf = (
            sector_df[sector_df["hazard"] == h]
            .set_index("sector")
            .reindex(SECTORS)
        )
        if hdf[["direct_loss_usd_millions_per_day", "total_loss_usd_millions_per_day"]].isna().any().any():
            raise ValueError(f"{model_dir}: missing sectors for {h}")

        direct = hdf["direct_loss_usd_millions_per_day"].values
        total_x = hdf["total_loss_usd_millions_per_day"].values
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

        ax.set_yticks(y)
        ax.set_yticklabels(ylabels, fontsize=9)
        ax.set_xlim(0, xmax)
        ax.set_ylim(-0.5, n - 0.5)
        ax.tick_params(left=False, labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(True)
        ax.spines["left"].set_linewidth(0.8)
        ax.grid(True, axis="x", linestyle=":", linewidth=0.6, alpha=0.5)

        panel_label(ax, f"({PANEL_LABELS[idx]}) {_panel_name(h, scalars.loc[h, 'estimate_label'])}")
        ax.set_xlabel("Output loss [million USD/day]", fontsize=10)
        ax.tick_params(axis="x", labelbottom=True)

    handles = [mpatches.Patch(color=C_DIRECT, label="Direct"),
               mpatches.Patch(color=C_INDIRECT, label="Indirect")]
    figure_legend(fig, handles)
    fig.tight_layout(h_pad=1.8, rect=(0, 0.04, 1, 1))
    pdf_out, png_out = save_figure(fig, figure_dir / "io_sector_loss")

    log.info("wrote %s, %s", pdf_out.name, png_out.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
