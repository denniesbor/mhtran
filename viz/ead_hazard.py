# viz/ead_hazard.py
# Role: visualize loss metrics without mixing evidence classes
# Author: Dennies Bor
# Description: reads classified scalar damage results and plots curve-based EDD,
#              annualized proxies, and scenario damage in separate panels.
#              No panel emits a total across hazards.

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from matplotlib.ticker import StrMethodFormatter

from configs import FIGURE_DIR
from configs import HOTSPOTS_DIR
from configs import apply_style
from configs import get_logger
from configs import COLORS as CATEGORY_COLORS
from configs import FULL_WIDTH
from configs import figure_legend
from configs import panel_label
from configs import save_figure
from utils import HAZARD_REGISTRY
from utils import ResultKind
from utils import THRESHOLD
from utils import get_hazard_contract


log = get_logger("viz_loss_metrics")

COLORS = tuple(CATEGORY_COLORS[name] for name in ("blue", "vermillion"))
EXPOSED_ALPHA = 0.3
HAZARD_ORDER = {
    hazard: order
    for order, hazard in enumerate(
        hazard_id
        for hazard_id in HAZARD_REGISTRY
        if hazard_id != "geomag_250yr"
    )
}


def _ordered(frame: pd.DataFrame) -> pd.DataFrame:
    ordered = frame.copy()
    ordered["_hazard_order"] = ordered["hazard"].map(HAZARD_ORDER)
    if ordered["_hazard_order"].isna().any():
        unknown = ordered.loc[ordered["_hazard_order"].isna(), "hazard"].tolist()
        raise ValueError(f"scalar results contain unknown hazard IDs: {unknown}")
    return ordered.sort_values("_hazard_order").drop(columns="_hazard_order")


def _basis_with_coverage(row: pd.Series, kind: str) -> str:
    coverage = np.asarray(
        [
            row[f"sub_{kind}_coverage_fraction"],
            row[f"line_{kind}_coverage_fraction"],
        ],
        dtype=float,
    )
    if (
        np.isinf(coverage).any()
        or (coverage < 0).any()
        or (coverage > 1).any()
        or (kind == "aal" and np.isnan(coverage).any())
    ):
        raise ValueError(f"{row['hazard']} has invalid curve coverage")
    labels = [f"{value:.2%}" if np.isfinite(value) else "not reported" for value in coverage]
    return f"{row['basis_label']}\nCoverage: substations {labels[0]}, lines {labels[1]}"


def _complete_empty_components(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    for scope in ("sub", "line"):
        for kind, unit in (("damage", "usd"), ("annualized_proxy", "usd_per_year")):
            total = f"{scope}_{kind}_{unit}"
            columns = [f"{scope}_{kind}_{group}_{unit}" for group in ("failed", "exposed")]
            known = frame[total].notna()
            # Empty categories are zero only when their sum agrees with a known subtotal.
            parts = frame.loc[known, columns].fillna(0)
            if not np.allclose(parts.sum(axis=1), frame.loc[known, total], rtol=1e-10, atol=1e-6):
                raise ValueError(f"loss components do not match reported {total}")
            frame.loc[known, columns] = parts
    return frame


def _coverage_table(frame: pd.DataFrame) -> str:
    """Render scientific support fractions from the plotted scalar inputs."""
    groups = {
        ResultKind.FULL_AAL.value: ("aal", "Curve integration"),
        ResultKind.ANNUALIZED_PROXY.value: ("annualized_proxy", "Annualized proxy"),
        ResultKind.SCENARIO_DAMAGE.value: ("damage", "Conditional damage"),
    }
    lines = [
        r"\begin{table}[H]", r"\centering",
        r"\caption{\textbf{Asset coverage of the reported physical losses.} Percentages use the full inventory of 11,094 substations and 13,908 lines. A dash means coverage was not reported. Unknown inputs are not treated as zero.}",
        r"\label{tab:loss-coverage}", r"\footnotesize",
        r"\begin{tabular}{@{}llrr@{}}", r"\hline",
        r"\rowcolor{tableheader}",
        r"Hazard & Quantity & Substations [\%] & Lines [\%] \\", r"\hline",
    ]
    for _, row in _ordered(frame).iterrows():
        kind, label = groups[row["result_kind"]]
        values = [row[f"{scope}_{kind}_coverage_fraction"] for scope in ("sub", "line")]
        cells = [f"{value * 100:.2f}" if pd.notna(value) else "--" for value in values]
        name = get_hazard_contract(row["hazard"]).display_name
        lines.append(f"{name} & {label} & {cells[0]} & {cells[1]} " + r"\\")
    lines.extend([r"\hline", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def _draw_panel(
    ax,
    frame: pd.DataFrame,
    *,
    components: tuple[tuple[str, str], ...],
    sigma_column: str | None,
    scale: float,
    title: str,
    x_label: str,
) -> None:
    if frame.empty:
        ax.text(
            0.5,
            0.5,
            "No results in this evidence class",
            transform=ax.transAxes,
            ha="center",
            va="center",
        )
        ax.set_axis_off()
        return

    frame = _ordered(frame)
    values = [frame[column].to_numpy(float) / scale for column, _ in components]
    totals = np.sum(values, axis=0)
    y = np.arange(len(frame))
    left = np.zeros(len(frame))

    colors = (COLORS[0], COLORS[0], COLORS[1], COLORS[1]) if len(components) == 4 else COLORS
    alphas = (1.0, EXPOSED_ALPHA, 1.0, EXPOSED_ALPHA) if len(components) == 4 else (1.0, 1.0)
    for component, color, alpha in zip(components, colors, alphas):
        column, label = component
        component_values = frame[column].to_numpy(float) / scale
        ax.barh(
            y,
            component_values,
            left=left,
            height=0.68,
            color=color,
            alpha=alpha,
            label=label,
        )
        left += component_values

    if sigma_column is not None:
        sigma = frame[sigma_column].to_numpy(float) / scale
        valid = np.isfinite(totals) & np.isfinite(sigma)
        ax.errorbar(
            totals[valid],
            y[valid],
            xerr=sigma[valid],
            fmt="none",
            color="#333333",
            capsize=3,
            linewidth=0.8,
        )

    labels = [textwrap.fill(get_hazard_contract(hazard).display_name, width=19)
              for hazard in frame["hazard"]]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_ylim(-0.6, len(frame) - 0.4)
    ax.set_xlabel(x_label)
    panel_label(ax, title)
    ax.set_xscale("linear")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(False, axis="y")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(left=False)
    ax.margins(x=0.1)
    ax.set_xlim(left=0)
    ax.text(1.025, 1.04, "Total", transform=ax.transAxes, fontsize=10,
            fontweight="bold", ha="left", va="bottom")

    for index, total in enumerate(totals):
        value = f"{total:,.2f}" if np.isfinite(total) else "Unknown"
        ax.text(1.025, index, value, transform=ax.get_yaxis_transform(),
                fontsize=10, ha="left", va="center")
        if not np.isfinite(total):
            ax.plot([0], [index], marker="x", color="gray", ms=5)


def main(*, model_dir: Path | None = None, output_dir: Path | None = None) -> int:
    model_dir = HOTSPOTS_DIR if model_dir is None else Path(model_dir)
    figure_dir = FIGURE_DIR if output_dir is None else Path(output_dir)
    apply_style()
    scalars_path = model_dir / "edr_scalars.parquet"
    if not scalars_path.is_file():
        raise FileNotFoundError(
            f"{scalars_path.name} missing, run scripts/fragility.py first"
        )

    scalars = pd.read_parquet(scalars_path)
    required = {
        "hazard",
        "result_kind",
        "basis_label",
        "probabilistic_total_eligible",
        "sub_damage_failed_usd",
        "sub_damage_exposed_usd",
        "line_damage_failed_usd",
        "line_damage_exposed_usd",
        "total_damage_sigma_usd",
        "sub_annualized_proxy_failed_usd_per_year",
        "sub_annualized_proxy_exposed_usd_per_year",
        "line_annualized_proxy_failed_usd_per_year",
        "line_annualized_proxy_exposed_usd_per_year",
        "total_annualized_proxy_sigma_usd_per_year",
        "sub_edd_usd_per_day",
        "line_edd_usd_per_day",
        "sub_aal_coverage_fraction",
        "line_aal_coverage_fraction",
    }
    required.update(
        f"{scope}_{kind}_coverage_fraction"
        for scope in ("sub", "line") for kind in ("damage", "annualized_proxy")
    )
    required.update(
        f"{scope}_{kind}_{unit}"
        for scope in ("sub", "line")
        for kind, unit in (("damage", "usd"), ("annualized_proxy", "usd_per_year"))
    )
    missing = sorted(required - set(scalars.columns))
    if missing:
        raise ValueError(
            f"{scalars_path} missing classified loss columns: {missing}"
        )

    scalars = _complete_empty_components(scalars)
    curves = scalars[scalars["probabilistic_total_eligible"]].copy()
    if not curves.empty:
        curves["basis_label"] = curves.apply(
            lambda row: _basis_with_coverage(row, "aal"),
            axis=1,
        )
    proxies = scalars[
        scalars["result_kind"] == ResultKind.ANNUALIZED_PROXY.value
    ].copy()
    scenarios = scalars[
        scalars["result_kind"] == ResultKind.SCENARIO_DAMAGE.value
    ].copy()
    for frame, kind in ((proxies, "annualized_proxy"), (scenarios, "damage")):
        if not frame.empty:
            frame["basis_label"] = frame.apply(lambda row: _basis_with_coverage(row, kind), axis=1)

    fig, axes = plt.subplots(3, 1, figsize=(FULL_WIDTH, 7.6), facecolor="white",
                             height_ratios=(2, 4, 4))
    _draw_panel(
        axes[0],
        curves,
        components=(
            ("sub_edd_usd_per_day", "Substations"),
            ("line_edd_usd_per_day", "Lines"),
        ),
        sigma_column=None,
        scale=1e6,
        title="(a) Expected daily damage",
        x_label="Expected daily damage [million USD/day]",
    )
    _draw_panel(
        axes[1],
        proxies,
        components=(
            (
                "sub_annualized_proxy_failed_usd_per_year",
                "Failed substations",
            ),
            (
                "sub_annualized_proxy_exposed_usd_per_year",
                "Substations below failure",
            ),
            (
                "line_annualized_proxy_failed_usd_per_year",
                "Failed lines",
            ),
            (
                "line_annualized_proxy_exposed_usd_per_year",
                "Lines below failure",
            ),
        ),
        sigma_column="total_annualized_proxy_sigma_usd_per_year",
        scale=1e6,
        title="(b) Annualized proxies",
        x_label="Annualized proxy [million USD/year]",
    )
    _draw_panel(
        axes[2],
        scenarios,
        components=(
            ("sub_damage_failed_usd", "Failed substations"),
            ("sub_damage_exposed_usd", "Substations below failure"),
            ("line_damage_failed_usd", "Failed lines"),
            ("line_damage_exposed_usd", "Lines below failure"),
        ),
        sigma_column="total_damage_sigma_usd",
        scale=1e9,
        title="(c) Scenario damage",
        x_label="Conditional damage [billion USD]",
    )

    _loss_legend(fig)
    fig.subplots_adjust(left=0.22, right=0.86, top=0.95, bottom=0.20, hspace=0.90)
    pdf_out, png_out = save_figure(fig, figure_dir / "loss_metrics_by_hazard")
    (figure_dir / "loss_coverage.tex").write_text(_coverage_table(scalars))
    log.info("wrote %s, %s", pdf_out.name, png_out.name)
    return 0


def _loss_legend(fig) -> None:
    handles = [
        Patch(color=COLORS[0], label="Substations"),
        Patch(color=COLORS[1], label="Transmission lines"),
        Patch(color=CATEGORY_COLORS["gray"], label=rf"Failed (EDR $\geq$ {THRESHOLD:.2f})"),
        Patch(color=CATEGORY_COLORS["gray"], alpha=EXPOSED_ALPHA,
              label=rf"Below failure (0 $<$ EDR $<$ {THRESHOLD:.2f})"),
        Line2D([], [], marker="x", ls="None", color=CATEGORY_COLORS["gray"], label="Unknown inputs"),
        Line2D([], [], marker="|", color="#333333", linewidth=0.8, label="Perturbation SD"),
    ]
    legend = figure_legend(fig, handles, ncol=2)
    legend.set_title("Failure classes apply to panels (b) and (c)", prop={"size": 10})


if __name__ == "__main__":
    sys.exit(main())
