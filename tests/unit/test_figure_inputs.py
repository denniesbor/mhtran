# Role: verify figure inputs preserve coverage and selected output paths
# Author: Dennies Bor
# Description: checks economic subtotals, missing population, and isolated figure runs.

from __future__ import annotations

import hashlib

import geopandas as gpd
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box
from shapely.geometry import LineString
from shapely.geometry import Point
from matplotlib.lines import Line2D
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
from PIL import Image

import run_viz
from configs import FULL_WIDTH
from configs import apply_style
from configs import figure_legend
from configs import panel_label
from configs import save_figure
import viz.ead_hazard as losses
import viz.io_sector_loss as economic
import viz.io_sector_loss_dodged as economic_dodged
import viz.multihazard_combined as exposure
import viz.pop_choropleth as population
import viz.spatial_ead as spatial
from utils import HAZARD_REGISTRY
from utils import ResultKind
import utils.load_data as loaders


def test_figure_panels_use_canonical_hazard_identifiers():
    assert set(economic.ACTIVE) <= set(HAZARD_REGISTRY)
    assert set(population.ACTIVE) <= set(HAZARD_REGISTRY)


def test_scenario_economic_titles_do_not_claim_annual_losses():
    assert economic._hazard_title("earthquake") == "Earthquake\nScenario economic loss"
    assert economic._hazard_title("fzg", "Covered subtotal").endswith("Covered subtotal")


def test_existing_seismic_csv_is_read_without_extracting_an_archive(tmp_path, monkeypatch):
    source = tmp_path / "seismic/hazard_output_CONUS/vs30-760/PGA/map.csv"
    source.parent.mkdir(parents=True)
    source.write_text("lon,lat,475\n-80,35,0.2\n")
    monkeypatch.setattr(loaders, "HAZARDS_DIR", tmp_path)
    monkeypatch.setattr(loaders, "_unzip_if_needed", lambda *args: pytest.fail("existing source was re-extracted"))
    frame = loaders.load_seismic_pga_map()
    assert frame["475"].tolist() == [0.2]


def test_economic_figures_use_labeled_subtotals_without_replacing_source_nulls(tmp_path):
    scalars = pd.DataFrame({
        "hazard": ["flood", "fzg"],
        "population_estimate_complete": [True, False],
        "pop_affected_people": [100.0, np.nan],
        "covered_pop_affected_people": [100.0, 200.0],
        "direct_loss_usd_millions_per_day": [3.0, np.nan],
        "total_loss_usd_millions_per_day": [5.0, np.nan],
        "covered_direct_loss_usd_millions_per_day": [3.0, 8.0],
        "covered_total_loss_usd_millions_per_day": [5.0, 12.0],
    })
    sectors = pd.DataFrame({
        "hazard": ["flood", "fzg"], "sector": ["AGR", "AGR"],
        "direct_loss_usd_millions_per_day": [3.0, np.nan],
        "total_loss_usd_millions_per_day": [5.0, np.nan],
        "covered_direct_loss_usd_millions_per_day": [3.0, 8.0],
        "covered_total_loss_usd_millions_per_day": [5.0, 12.0],
    })
    scalars.to_parquet(tmp_path / "io_scalars.parquet")
    sectors.to_parquet(tmp_path / "io_sector.parquet")
    before = hashlib.sha256((tmp_path / "io_scalars.parquet").read_bytes()).hexdigest()

    plotted_sectors, plotted = economic._load_results(tmp_path)

    assert plotted.loc["fzg", "total_loss_usd_millions_per_day"] == 12.0
    assert plotted.loc["fzg", "pop_affected_people"] == 200.0
    assert plotted.loc["fzg", "estimate_label"] == "Covered subtotal"
    assert plotted.loc["flood", "estimate_label"] == "Complete estimate"
    assert plotted_sectors.iloc[1].total_loss_usd_millions_per_day == 12.0
    assert pd.isna(pd.read_parquet(tmp_path / "io_scalars.parquet").iloc[1].total_loss_usd_millions_per_day)
    assert hashlib.sha256((tmp_path / "io_scalars.parquet").read_bytes()).hexdigest() == before


def test_economic_figures_reject_missing_selected_inputs(tmp_path):
    with pytest.raises(FileNotFoundError, match="io_sector.parquet"):
        economic._load_results(tmp_path)


def test_missing_loss_components_are_not_drawn_as_zero():
    frame = pd.DataFrame({
        "hazard": ["wind"], "basis_label": ["1% source exceedance"],
        "sub": [np.nan], "line": [np.nan],
    })
    figure, axis = plt.subplots()
    try:
        losses._draw_panel(
            axis, frame, components=(("sub", "Substations"), ("line", "Lines")),
            sigma_column=None, scale=1.0, title="Loss", x_label="USD",
        )
        assert all(np.isnan(patch.get_width()) for patch in axis.patches)
        assert any(line.get_marker() == "x" for line in axis.lines)
    finally:
        plt.close(figure)


def test_empty_loss_groups_are_zero_only_when_the_reported_subtotal_agrees():
    frame = pd.DataFrame(index=range(3))
    for scope in ("sub", "line"):
        for kind, unit in (("damage", "usd"), ("annualized_proxy", "usd_per_year")):
            frame[f"{scope}_{kind}_{unit}"] = [0.0, 12.0, np.nan]
            frame[f"{scope}_{kind}_failed_{unit}"] = [np.nan] * 3
            frame[f"{scope}_{kind}_exposed_{unit}"] = [np.nan, 12.0, np.nan]
    result = losses._complete_empty_components(frame)
    assert result.loc[0, "sub_damage_failed_usd"] == 0.0
    assert result.loc[1, "sub_damage_failed_usd"] == 0.0
    assert pd.isna(result.loc[2, "sub_damage_failed_usd"])
    assert pd.isna(frame.loc[0, "sub_damage_failed_usd"])


def test_missing_loss_group_cannot_conceal_an_inconsistent_subtotal():
    frame = pd.DataFrame({
        "sub_damage_usd": [12.0], "sub_damage_failed_usd": [np.nan], "sub_damage_exposed_usd": [11.0],
    })
    with pytest.raises(ValueError, match="components do not match"):
        losses._complete_empty_components(frame)


def test_population_map_keeps_unknown_values_and_combines_shared_sites():
    polygons = gpd.GeoDataFrame({
        "sub_id": ["a", "b", "c"], "site_id": ["shared", "shared", "unknown"],
        "POP20": [10.0, 10.0, np.nan],
    }, geometry=[box(0, 0, 1, 1), box(0, 0, 1, 1), box(1, 0, 2, 1)], crs=4326)
    affected = pd.DataFrame({"SS_ID": ["c", "b", "a"]})

    selected, total, missing = population._affected_population(polygons, affected, weighted=False)

    assert total == 20.0
    assert missing == 1
    assert len(selected) == 2
    assert selected.set_index("site_id").loc["shared", "_pop_weight"] == 20.0
    assert pd.isna(selected.set_index("site_id").loc["unknown", "_pop_weight"])


def test_population_map_rejects_missing_failure_probabilities():
    polygons = gpd.GeoDataFrame({"sub_id": ["a"], "site_id": ["a"], "POP20": [10.0]},
                                geometry=[box(0, 0, 1, 1)], crs=4326)
    affected = pd.DataFrame({"SS_ID": ["a"], "mean_failure_prob": [np.nan]})
    with pytest.raises(ValueError, match="failure probabilities"):
        population._affected_population(polygons, affected, weighted=True)


def test_figure_runner_passes_explicit_inputs_without_running_other_plots(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(economic, "main", lambda **kwargs: calls.append(kwargs) or 0)
    monkeypatch.setattr(run_viz.network_assets, "main", lambda **kwargs: pytest.fail("unselected plot ran"))
    assert run_viz.main(
        hotspots_dir=tmp_path / "model", economics_dir=tmp_path / "economics",
        output_dir=tmp_path / "figures", only=["io_sector_loss"],
    ) == 0
    assert calls == [{"model_dir": tmp_path / "economics", "output_dir": tmp_path / "figures"}]


def test_figure_runner_rejects_unknown_plot_names():
    with pytest.raises(ValueError, match="unknown figure"):
        run_viz.main(only=["unrecognized"])


def test_publication_exports_use_requested_width_below_eight_inches(tmp_path):
    assert FULL_WIDTH == 7.9 and FULL_WIDTH <= 8
    apply_style()
    figure, axis = plt.subplots(figsize=(FULL_WIDTH, 3))
    axis.plot([0, 1], [0, 1])
    panel_label(axis, "(a) Example")
    figure_legend(figure, [Line2D([], [], label="Series")])
    pdf, png = save_figure(figure, tmp_path / "figure")
    with Image.open(png) as image:
        assert image.width == round(7.9 * 300)
    data = pdf.read_bytes()
    assert data.startswith(b"%PDF-")
    assert b"/CreationDate" not in data and b"/ModDate" not in data


@pytest.fixture
def network_asset_inputs(monkeypatch):
    module = run_viz.network_assets
    substations = gpd.GeoDataFrame(
        {"SS_TYPE": ["transmission", "generation"]},
        geometry=[Point(-80, 35), Point(-81, 36)], crs=4326,
    )
    lines = gpd.GeoDataFrame(
        {"V": [161, 345]},
        geometry=[LineString([(-80, 35), (-81, 36)]), LineString([(-82, 37), (-83, 38)])], crs=4326,
    )
    nodes = gpd.GeoDataFrame(
        {"node_type": ["tower"] * 200 + ["synthetic"]},
        geometry=[Point(-80 + index / 1000, 35) for index in range(201)], crs=4326,
    )
    monkeypatch.setattr(module, "load_subs", lambda: substations)
    monkeypatch.setattr(module, "load_lines", lambda: lines)
    monkeypatch.setattr(module, "load_nodes", lambda: nodes)
    monkeypatch.setattr(module, "_add_basemap", lambda axis: None)
    return substations, lines, nodes


def test_framework_can_be_rebuilt_without_hazard_inputs(tmp_path):
    assert run_viz.main(output_dir=tmp_path, only=["framework"]) == 0
    assert (tmp_path / "mh_framework.pdf").is_file()
    assert (tmp_path / "mh_framework.png").is_file()


def test_framework_has_separate_loss_and_allocation_branches_without_network_inputs(tmp_path, monkeypatch):
    module = run_viz.network_assets
    for loader in ("load_lines", "load_subs", "load_nodes"):
        monkeypatch.setattr(module, loader, lambda: pytest.fail("framework loaded network data"))

    def inspect(figure, stem):
        try:
            figure.canvas.draw()
            renderer = figure.canvas.get_renderer()
            assert len(figure.axes) == 1
            workflow = figure.axes[0]
            rectangles = [patch for patch in workflow.patches if isinstance(patch, Rectangle)]
            for text in workflow.texts:
                label = text.get_window_extent(renderer)
                candidates = [rectangle.get_window_extent(renderer) for rectangle in rectangles
                              if rectangle.contains_point(workflow.transData.transform(text.get_position()))]
                bounds = min(candidates, key=lambda bounds: bounds.width * bounds.height)
                assert bounds.x0 <= label.x0 and label.x1 <= bounds.x1, text.get_text()
                assert bounds.y0 <= label.y0 and label.y1 <= bounds.y1, text.get_text()
            labels = [text.get_text() for text in workflow.texts]
            assert "Expected daily damage [USD/day]" in labels
            assert "Annualized proxies [USD/year]" in labels
            assert "Scenario damage [USD]" in labels
            assert "Area\nallocation" in labels and "Developed land\nallocation" in labels
            assert labels.count("Affected\npopulation\n[people]") == 2
            assert labels.count("Output loss\n[USD/day]") == 2
            for kind in (ResultKind.FULL_AAL, ResultKind.ANNUALIZED_PROXY, ResultKind.SCENARIO_DAMAGE):
                names = [contract.display_name for key, contract in HAZARD_REGISTRY.items()
                         if contract.result_kind == kind and key != "geomag_250yr"]
                matching = [label for label in labels if all(name in label.replace("\n", " ") for name in names)]
                assert len(matching) == 1
        finally:
            plt.close(figure)
        return stem.with_suffix(".pdf"), stem.with_suffix(".png")

    monkeypatch.setattr(module, "save_figure", inspect)
    assert module.framework(output_dir=tmp_path) == 0


def test_national_network_has_unchanged_inputs_and_an_unclipped_title(tmp_path, monkeypatch, network_asset_inputs):
    module = run_viz.network_assets
    substations, lines, nodes = network_asset_inputs
    draw_network = module._draw_network
    captured = []

    def draw(axis, low, high, towers, subs):
        assert low == [list(lines.geometry.iloc[0].coords)]
        assert high == [list(lines.geometry.iloc[1].coords)]
        expected_towers = nodes[nodes["node_type"] == "tower"].sample(frac=0.01, random_state=42)
        assert towers.index.tolist() == expected_towers.index.tolist()
        assert subs.geometry.equals(substations.geometry)
        captured.append(True)
        draw_network(axis, low, high, towers, subs)

    def inspect(figure, stem):
        try:
            figure.canvas.draw()
            assert len(figure.axes) == 1
            assert figure.axes[0].projection == module.PROJ
            title = figure.axes[0].texts[0].get_window_extent(figure.canvas.get_renderer())
            assert title.y1 <= figure.bbox.height
            assert title.x0 >= 0 and title.x1 <= figure.bbox.width
        finally:
            plt.close(figure)
        return stem.with_suffix(".pdf"), stem.with_suffix(".png")

    monkeypatch.setattr(module, "_draw_network", draw)
    monkeypatch.setattr(module, "save_figure", inspect)
    assert module.main(output_dir=tmp_path) == 0
    assert captured == [True]


@pytest.mark.parametrize("layout", [exposure._exposure_axes, spatial._damage_axes])
def test_national_map_panels_preserve_the_projected_geographic_aspect(layout):
    figure, axes = layout()
    try:
        assert len(axes) == 10
        assert sum(axis.get_visible() for axis in figure.axes) == 10
        for axis in axes:
            bounds = axis.get_position()
            displayed_ratio = bounds.width * figure.get_figwidth() / (bounds.height * figure.get_figheight())
            projected_ratio = np.diff(axis.get_xlim())[0] / np.diff(axis.get_ylim())[0]
            assert axis.get_aspect() == 1
            assert np.isclose(displayed_ratio, projected_ratio)
    finally:
        plt.close(figure)


def test_exposure_last_panel_is_left_of_the_legend_without_overlaps():
    apply_style()
    figure, axes = exposure._exposure_axes()
    try:
        for axis, panel in zip(axes, exposure.PANELS):
            cmap, norm = exposure._panel_norm_cmap(panel)
            exposure._panel_cbar(axis, panel, cmap, norm)
        exposure._exposure_legend(figure)
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        legend = figure.legends[0].get_window_extent(renderer)
        last_cell = axes[-1].get_subplotspec()
        assert last_cell.rowspan.start == 3 and last_cell.colspan.start == 0
        for axis in axes:
            assert not legend.overlaps(axis.get_window_extent(renderer))
        for axis in figure.axes[12:]:
            assert not legend.overlaps(axis.get_window_extent(renderer))
            assert not legend.overlaps(axis.xaxis.label.get_window_extent(renderer))
        whitespace_left = figure.axes[10].get_subplotspec().get_position(figure).x0
        whitespace_right = figure.axes[11].get_subplotspec().get_position(figure).x1
        assert legend.x0 >= whitespace_left * figure.bbox.width
        assert legend.x1 <= whitespace_right * figure.bbox.width
        assert legend.y0 >= 0 and legend.y1 <= figure.bbox.height
    finally:
        plt.close(figure)


def test_population_sites_apply_asset_probabilities_before_combining_affected_members():
    allocated = gpd.GeoDataFrame({
        "sub_id": ["a", "b", "c", "d"], "site_id": ["shared", "shared", "unknown", "shared"],
        "POP20": [100.0, 20.0, np.nan, 200.0],
    }, geometry=[Point(-80, 35), Point(-80, 35), Point(-81, 35), Point(-80, 35)], crs=4326)
    original = allocated.copy()
    affected = pd.DataFrame({"SS_ID": ["c", "b", "a"], "mean_failure_prob": [0.7, 0.2, 0.5]})
    selected, total, missing = population._affected_population(allocated, affected, weighted=True)
    assert total == 54
    assert missing == 1
    assert len(selected) == 2
    assert selected.set_index("site_id").loc["shared", "_pop_weight"] == 54
    assert selected.geometry.eq(original.geometry.loc[selected.index]).all()
    pd.testing.assert_frame_equal(allocated, original)


def test_population_display_uses_discrete_classes_at_saved_coordinates():
    values = [1, 999, 1000, 9999, 10000, 99999, 100000, 999999, 1000000, 0, np.nan]
    sites = gpd.GeoDataFrame({"_pop_weight": values},
                             geometry=[Point(-100 + index, 35) for index in range(len(values))], crs=4326)
    figure, axis = plt.subplots(subplot_kw={"projection": population.PC})
    try:
        population._draw_population_points(axis, sites)
        positive, zero, unknown = axis.collections
        expected_classes = [0, 0, 1, 1, 2, 2, 3, 3, 4]
        assert np.allclose(positive.get_facecolors(), [mcolors.to_rgba(population.POPULATION_COLORS[i])
                                                    for i in expected_classes])
        assert np.allclose(positive.get_offsets(), [[-100 + index, 35] for index in range(9)])
        assert np.allclose(zero.get_offsets(), [[-91, 35]])
        assert np.allclose(unknown.get_offsets(), [[-90, 35]])
    finally:
        plt.close(figure)


@pytest.mark.parametrize("value", [-1, np.inf])
def test_population_display_rejects_invalid_known_population(value):
    sites = gpd.GeoDataFrame({"_pop_weight": [value]}, geometry=[Point(-80, 35)], crs=4326)
    with pytest.raises(ValueError, match="nonnegative finite"):
        population._draw_population_points(None, sites)


def test_incomplete_economic_panels_have_a_caption_marker():
    assert economic._panel_name("fzg", "Covered subtotal").endswith("*")
    assert not economic._panel_name("flood", "Complete estimate").endswith("*")


@pytest.mark.parametrize(("panels", "expected"), [
    ([], ""),
    (["c"], "Panel (c) excludes substations without population estimates"),
    (["a", "f"], "Panels (a) and (f) exclude substations without population estimates"),
])
def test_economic_legend_identifies_panels_with_missing_population(panels, expected):
    apply_style()
    figure = plt.figure(figsize=(FULL_WIDTH, 7.4))
    try:
        economic_dodged._economic_legend(figure, incomplete_panels=panels)
        figure.canvas.draw()
        legend = figure.legends[0]
        assert [text.get_text() for text in legend.get_texts()] == ["Direct", "Indirect"]
        assert legend.get_title().get_text() == expected
        bounds = legend.get_window_extent(figure.canvas.get_renderer())
        assert bounds.x0 >= 0 and bounds.x1 <= figure.bbox.width
        assert bounds.y0 >= 0 and bounds.y1 < 0.09 * figure.bbox.height
    finally:
        plt.close(figure)


def test_coverage_table_preserves_partial_and_unreported_support():
    frame = pd.DataFrame({
        "hazard": ["tornado", "geomag"], "result_kind": ["annualized_proxy"] * 2,
        "sub_annualized_proxy_coverage_fraction": [406 / 11094, np.nan],
        "line_annualized_proxy_coverage_fraction": [4015 / 13908, np.nan],
    })
    table = losses._coverage_table(frame)
    assert "3.66 & 28.87" in table
    assert "Geomagnetic storm & Annualized proxy & -- & --" in table


def test_spatial_colorbar_label_fits_the_export_without_changing_limits():
    apply_style()
    figure = plt.figure(figsize=(FULL_WIDTH, 8))
    norm = LogNorm(vmin=1, vmax=114893943.13)
    try:
        spatial._add_colorbar(figure, norm)
        figure.canvas.draw()
        axis = figure.axes[0]
        bounds = axis.xaxis.label.get_window_extent(figure.canvas.get_renderer())
        assert bounds.y0 >= 0
        assert bounds.x0 >= 0 and bounds.x1 <= figure.bbox.width
        assert axis.get_xticks()[-1] == 100_000_000
        assert norm.vmin == 1 and norm.vmax == 114893943.13
    finally:
        plt.close(figure)


def test_loss_panels_use_linear_ticks_and_preserve_every_component():
    apply_style()
    frame = pd.DataFrame({
        "hazard": ["wildfire", "fzg"],
        "sub_failed": [0.0, 300.0], "sub_exposed": [0.1, 20.0],
        "line_failed": [0.0, 400.0], "line_exposed": [0.6, 10.0],
        "sigma": [0.07, 73.0],
    })
    columns = ("sub_failed", "sub_exposed", "line_failed", "line_exposed")
    figure, axis = plt.subplots()
    try:
        losses._draw_panel(
            axis, frame, components=tuple((column, column) for column in columns),
            sigma_column="sigma", scale=1.0, title="Damage", x_label="Damage [USD]",
        )
        figure.canvas.draw()
        assert axis.get_xscale() == "linear"
        assert axis.get_xlim()[0] == 0
        for index, column in enumerate(columns):
            bars = axis.patches[2 * index:2 * (index + 1)]
            assert np.allclose([bar.get_width() for bar in bars], frame[column])
            previous = frame[list(columns[:index])].sum(axis=1)
            assert np.allclose([bar.get_x() for bar in bars], previous)
        assert axis.patches[0].get_facecolor()[:3] == axis.patches[2].get_facecolor()[:3]
        assert axis.patches[2].get_alpha() == losses.EXPOSED_ALPHA
        assert axis.patches[4].get_facecolor()[:3] == axis.patches[6].get_facecolor()[:3]
        assert axis.patches[6].get_alpha() == losses.EXPOSED_ALPHA
        totals = [text for text in axis.texts if text.get_position()[0] > 1]
        assert [text.get_text() for text in totals] == ["Total", "0.70", "730.00"]
        assert all(text.get_position()[0] > 1 for text in totals)
        assert not any("10^" in tick.get_text() for tick in axis.get_xticklabels())
    finally:
        plt.close(figure)


def test_loss_legend_separates_asset_identity_from_defined_failure_classes():
    apply_style()
    figure = plt.figure(figsize=(FULL_WIDTH, 7.6))
    try:
        losses._loss_legend(figure)
        figure.canvas.draw()
        legend = figure.legends[0]
        labels = [text.get_text() for text in legend.get_texts()]
        assert labels[:2] == ["Substations", "Transmission lines"]
        assert labels[2] == r"Failed (EDR $\geq$ 0.50)"
        assert labels[3] == r"Below failure (0 $<$ EDR $<$ 0.50)"
        assert legend.get_title().get_text() == "Failure classes apply to panels (b) and (c)"
        assert not any("," in label or "(a)" in label for label in labels)
        bounds = legend.get_window_extent(figure.canvas.get_renderer())
        assert bounds.x0 >= 0 and bounds.x1 <= figure.bbox.width
        assert bounds.y0 >= 0 and bounds.y1 < 0.20 * figure.bbox.height
    finally:
        plt.close(figure)


@pytest.mark.parametrize("layout", [spatial._damage_axes, population._population_axes])
def test_map_columns_fill_their_cells_without_distorting_geography(layout):
    apply_style()
    figure, axes = layout()
    try:
        for index, axis in enumerate(axes):
            panel_label(axis, f"({chr(97 + index)}) Freezing rain and wind")
        figure.canvas.draw()
        for left, right in zip(axes[::2], axes[1::2]):
            first, second = left.get_position(), right.get_position()
            assert 0 < second.x0 - first.x1 < 0.08 * first.width
            assert np.isclose(first.y0, second.y0)
            for axis in (left, right):
                bounds = axis.get_position()
                displayed = bounds.width * figure.get_figwidth() / (bounds.height * figure.get_figheight())
                projected = np.diff(axis.get_xlim())[0] / np.diff(axis.get_ylim())[0]
                assert np.isclose(displayed, projected)
        renderer = figure.canvas.get_renderer()
        for axis in axes:
            title = axis.texts[0].get_window_extent(renderer)
            assert title.x0 >= 0 and title.x1 <= figure.bbox.width
            assert title.y1 <= figure.bbox.height
    finally:
        plt.close(figure)


def test_spatial_damage_has_two_columns_and_a_shared_key_after_panel_j():
    apply_style()
    figure, axes = spatial._damage_axes()
    norm = LogNorm(vmin=1, vmax=114893943.13)
    try:
        spatial._add_colorbar(figure, norm)
        spatial._damage_legend(figure)
        figure.canvas.draw()
        assert len(axes) == 10
        assert [axis.get_subplotspec().colspan.start for axis in axes] == [0, 1] * 5
        assert [axis.get_subplotspec().rowspan.start for axis in axes] == [i // 2 for i in range(10)]
        assert spatial.CMAP.name == "viridis"
        renderer = figure.canvas.get_renderer()
        legend = figure.legends[0].get_window_extent(renderer)
        colorbar = figure.axes[-1]
        colorbar_bounds = colorbar.get_tightbbox(renderer)
        assert not legend.overlaps(colorbar_bounds)
        for bounds in (legend, colorbar_bounds):
            assert bounds.x0 >= 0 and bounds.x1 <= figure.bbox.width
            assert bounds.y0 >= 0
            assert bounds.y1 < min(axis.get_window_extent(renderer).y0 for axis in axes)
        assert norm.vmin == 1 and norm.vmax == 114893943.13
    finally:
        plt.close(figure)
