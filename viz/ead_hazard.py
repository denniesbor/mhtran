# viz/ead_hazard.py
# Role: expected daily damage stacked bar chart and mean EDR panel
# Author: Dennies Bor
# Description: reads data/hotspots/edr_scalars.parquet and plots a 1x2 figure:
#              left — EAD by hazard segmented into sub/line failed/exposed;
#              right — mean EDR comparison.
#              Writes figures/ead_by_hazard.{pdf,png}.

from __future__ import annotations

import sys

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from configs import FIGURE_DIR, HOTSPOTS_DIR, apply_style, get_logger

log = get_logger("viz_ead_hazard")

HAZARD_BASIS = {
    "earthquake": "475-yr RP",
    "flood":      "100-yr RP",
    "landslide":  "Annual",
    "wildfire":   "Annual",
    "lightning":  "Annual",
    "wind":       "100-yr RP",
    "hail":       "Annual",
    "tornado":    "Annual",
    "fzg":        "50-yr RP",
    "geomag":     "100-yr RP",
}
HAZARD_LABELS = {
    "earthquake": "Earthquake",
    "flood":      "Flood",
    "landslide":  "Landslide",
    "wildfire":   "Wildfire",
    "lightning":  "Lightning",
    "wind":       "Wind",
    "hail":       "Hail",
    "tornado":    "Tornado",
    "fzg":        "Freezing rain + wind",
    "geomag":     "Geomagnetic storm",
}

# symlog threshold: below LINTHRESH the axis is linear, above it is log
LINTHRESH = 1.0

C_SUB_FAIL  = "#01665e"
C_SUB_EXP   = "#80cdc1"
C_LINE_FAIL = "#8c510a"
C_LINE_EXP  = "#dfc27d"


def main() -> int:
    apply_style()

    scalars_path = HOTSPOTS_DIR / "edr_scalars.parquet"
    if not scalars_path.exists():
        raise FileNotFoundError(f"{scalars_path.name} missing -- run scripts/fragility.py first")

    df = pd.read_parquet(scalars_path)
    df = df[df["hazard"].isin(HAZARD_LABELS)].copy()

    df["total"] = (
        df["sub_ead_failed"] + df["sub_ead_exposed"]
        + df["line_ead_failed"] + df["line_ead_exposed"]
    ) / 1e6

    df = df.sort_values("total").reset_index(drop=True)

    hazards       = df["hazard"].tolist()
    sub_fail      = df["sub_ead_failed"].values  / 1e6
    sub_exp       = df["sub_ead_exposed"].values / 1e6
    line_fail     = df["line_ead_failed"].values / 1e6
    line_exp      = df["line_ead_exposed"].values / 1e6
    total_sigma   = df["total_ead_sigma"].values  / 1e6
    mean_edr_sub  = df["mean_edr_sub"].values
    mean_edr_line = df["mean_edr_line"].values
    total         = df["total"].values
    labels        = [HAZARD_LABELS[h] for h in hazards]
    bases         = [HAZARD_BASIS[h]  for h in hazards]

    n = len(hazards)
    y = np.arange(n)
    bar_h = 0.72

    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(9, 5.5), facecolor="white",
        gridspec_kw={"width_ratios": [3, 1], "wspace": 0.07},
    )

    l0 = np.zeros(n)
    for vals, color, lbl in [
        (sub_fail,  C_SUB_FAIL,  "Substations -- failed"),
        (sub_exp,   C_SUB_EXP,   "Substations -- exposed"),
        (line_fail, C_LINE_FAIL, "Lines -- failed"),
        (line_exp,  C_LINE_EXP,  "Lines -- exposed"),
    ]:
        ax.barh(y, vals, left=l0, height=bar_h, color=color, alpha=0.92, label=lbl)
        l0 += vals

    ax.errorbar(total, y, xerr=total_sigma,
                fmt="none", color="#333333",
                capsize=3, capthick=0.8, elinewidth=0.8, zorder=5)

    for yi in y:
        ax.axhline(yi, color="gray", linewidth=0.3, alpha=0.3, zorder=0)

    for i, (t, s, b) in enumerate(zip(total, total_sigma, bases)):
        x_ann = max(t + s, t * 1.05) * 1.08
        ax.text(x_ann, i, f"${t:.1f}M  [{b}]",
                va="center", ha="left", fontsize=7.5, color="#333333")

    ax.set_xscale("symlog", linthresh=LINTHRESH, linscale=0.5)
    ax.set_xticks([0, 0.1, 1, 10, 100, 1000])
    ax.set_xticklabels(["0", "0.1", "1", "10", "100", "1000"], fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("Expected daily damage ($M / day, symlog scale)", fontsize=10)
    ax.set_xlim(0, total.max() * 2.5)
    ax.set_ylim(-0.5, n - 0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(left=False)
    ax.grid(True, axis="x", linestyle=":", linewidth=0.6, alpha=0.5)

    ax.text(0.0, 1.09, "Expected daily damage to the US bulk transmission network",
            fontsize=11, transform=ax.transAxes, ha="left", va="bottom")
    ax.text(0.0, 1.03, "MISO MTEP24 unit costs -- basis varies by hazard (see annotations)",
            fontsize=9,  transform=ax.transAxes, ha="left", va="bottom")

    ax.legend(
        loc="lower right", frameon=False, fontsize=8.5,
        handles=[
            mpatches.Patch(color=C_SUB_FAIL,  alpha=0.92,
                           label="Substations -- failed (EDR $\\geq$ 0.5)"),
            mpatches.Patch(color=C_SUB_EXP,   alpha=0.92,
                           label="Substations -- exposed (EDR $<$ 0.5)"),
            mpatches.Patch(color=C_LINE_FAIL,  alpha=0.92,
                           label="Lines -- failed (EDR $\\geq$ 0.5)"),
            mpatches.Patch(color=C_LINE_EXP,   alpha=0.92,
                           label="Lines -- exposed (EDR $<$ 0.5)"),
        ],
        handlelength=1.2, labelspacing=0.3,
    )

    ax2.barh(y - 0.18, mean_edr_sub  * 100, height=bar_h / 2.2,
             color=C_SUB_FAIL, alpha=0.85)
    ax2.barh(y + 0.18, mean_edr_line * 100, height=bar_h / 2.2,
             color=C_LINE_FAIL, alpha=0.85)

    for yi in y:
        ax2.axhline(yi, color="gray", linewidth=0.3, alpha=0.3, zorder=0)

    ax2.set_xscale("symlog", linthresh=1.0, linscale=0.5)
    ax2.set_xticks([0, 1, 10, 100])
    ax2.set_xticklabels(["0", "1", "10", "100"], fontsize=8)
    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.set_xlabel("Mean EDR (%)", fontsize=9)
    ax2.set_xlim(0, max(mean_edr_sub.max(), mean_edr_line.max()) * 100 * 2.0)
    ax2.set_ylim(-0.5, n - 0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.tick_params(left=False)
    ax2.grid(True, axis="x", linestyle=":", linewidth=0.6, alpha=0.5)
    ax2.text(0.0, 1.09, "Mean Expected Damage Ratio",
             fontsize=11, transform=ax2.transAxes, ha="left", va="bottom")
    ax2.text(0.0, 1.03, "Substations (dark) / Lines (light)",
             fontsize=9,  transform=ax2.transAxes, ha="left", va="bottom")

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    pdf_out = FIGURE_DIR / "ead_by_hazard.pdf"
    png_out = FIGURE_DIR / "ead_by_hazard.png"
    plt.savefig(pdf_out, bbox_inches="tight", facecolor="white")
    plt.savefig(png_out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    log.info("wrote %s, %s", pdf_out.name, png_out.name)
    log.info("\n%s", "=" * 95)
    log.info("  PLOTTED EAD / EDR SUMMARY")
    log.info("%s", "=" * 95)
    log.info(
        "  %-22s %12s %12s %12s %12s %12s %10s %10s %14s",
        "Hazard",
        "SubFail",
        "SubExp",
        "LineFail",
        "LineExp",
        "Total",
        "+-1sigma",
        "EDR_sub",
        "EDR_line",
    )
    log.info("  %s", "-" * 105)

    total_ead = 0.0

    for i, h in enumerate(hazards):
        total_ead += total[i]

        log.info(
            "  %-22s %12.3f %12.3f %12.3f %12.3f %12.3f %10.3f %9.2f%% %13.2f%%  [%s]",
            labels[i],
            sub_fail[i],
            sub_exp[i],
            line_fail[i],
            line_exp[i],
            total[i],
            total_sigma[i],
            mean_edr_sub[i] * 100,
            mean_edr_line[i] * 100,
            bases[i],
        )

    log.info("  %s", "-" * 105)
    log.info("  %-22s %63.3f", "TOTAL EAD ($M/day)", total_ead)
    log.info("%s\n", "=" * 95)
    return 0


if __name__ == "__main__":
    sys.exit(main())
