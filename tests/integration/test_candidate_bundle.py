# Role: verify isolated candidate costs, losses, economics, and contract export
# Author: Dennies Bor
# Description: runs production entry points on compact fixtures and checks
#              stable asset identity, proxy coverage, and preservation of live files.

from __future__ import annotations

import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point

import scripts.cost_model as costs
import scripts.econ as economics
import scripts.export_validation_contract as export
import scripts.fragility as losses
from utils import ArtifactSet
from utils import HAZARD_CONFIG
from utils import HAZARD_REGISTRY
from utils.risk import VALIDATION_EXPOSURE_REGISTRY


@pytest.fixture
def candidate_inputs(tmp_path, monkeypatch):
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    live = tmp_path / "live"
    live.mkdir()
    subs = gpd.GeoDataFrame({
        "SS_ID": ["a", "b", "c"],
        "LINE_VOLTS": [[230], [230], [230]],
        "connected_tl_id": [["la"], ["lb"], ["lc"]],
        "lon": [-80.0, -81.0, -82.0],
        "lat": [30.0, 31.0, 32.0],
    }, geometry=[Point(-80, 30), Point(-81, 31), Point(-82, 32)], crs="EPSG:4326")
    lines = gpd.GeoDataFrame({
        "name": ["la", "lb", "lc"], "V": [230.0] * 3, "length": [1.0, 2.0, 3.0],
    }, geometry=subs.geometry.copy(), crs=subs.crs)

    for hazard, config in HAZARD_CONFIG.items():
        for scope, base, file_key in (("sub", subs, "subs_file"), ("line", lines, "lines_file")):
            frame = base.copy()
            intensity = 5.0 if hazard == "tornado" else 1.0
            frame[config[f"{scope}_im_col"]] = intensity
            if config["rate_col"] is not None:
                frame[config["rate_col"][scope]] = [np.nan, 0.0, 0.2]
            if hazard == "earthquake":
                points = config[f"{scope}_curve_points"]
                for (column, _), rate in zip(points, np.geomspace(1.0, 1e-8, len(points)), strict=True):
                    frame[column] = rate
            if hazard == "flood":
                points = config[f"{scope}_curve_points"]
                for (column, _), depth in zip(points, np.linspace(0, 4, len(points)), strict=True):
                    frame[column] = depth
            if scope == "sub":
                exposure = next(item for item in VALIDATION_EXPOSURE_REGISTRY.values() if item.risk_hazard_id == hazard)
                if exposure.predictor_field not in frame:
                    frame[exposure.predictor_field] = 1.0
            frame.iloc[::-1].to_parquet(candidate / f"{config[file_key]}.parquet")

    for period in (100, 250):
        affected = subs.iloc[[0]][["SS_ID", "geometry"]].copy()
        affected["mean_failure_prob"] = 0.5
        affected["failure_mode"] = "direct"
        affected.to_parquet(candidate / f"affected_subs_geomag_{period}yr.parquet")

    for module, names in (
        (costs, ("SUBS_OUT", "LINES_OUT")),
        (losses, ("SUBS_OUT", "LINES_OUT", "SCALAR_OUT")),
        (economics, ("SCALARS_OUT", "SECTOR_OUT")),
    ):
        monkeypatch.setattr(module, "HOTSPOTS_DIR", live)
        for name in names:
            path = live / getattr(module, name).name
            path.write_bytes(b"preserved")
            monkeypatch.setattr(module, name, path)
    monkeypatch.setattr(costs, "load_subs", lambda: subs.copy())
    monkeypatch.setattr(costs, "load_lines", lambda: lines.copy())
    monkeypatch.setattr(losses, "load_subs", lambda: subs.copy())

    def artifacts(module, directory, dependencies):
        outputs = module._output_paths(directory)
        if module is losses:
            outputs = (*outputs, *losses._affected_output_paths(directory))
        return ArtifactSet(
            producer=Path(module.__file__).stem,
            outputs=outputs,
            dependencies=dependencies,
            root=tmp_path,
        )

    monkeypatch.setattr(costs, "_artifacts", lambda directory: artifacts(costs, directory, ()))
    monkeypatch.setattr(losses, "_artifacts", lambda directory: artifacts(
        losses, directory, (
            *losses._hazard_input_paths(directory),
            directory / "subs_cost.parquet", directory / "lines_cost.parquet",
            directory / "affected_subs_geomag_100yr.parquet",
        ),
    ))
    monkeypatch.setattr(economics, "_artifacts", lambda directory: artifacts(
        economics, directory, economics._affected_input_paths(directory),
    ))
    for variable in ("IO_DIR", "TILES_DIR"):
        directory = tmp_path / variable
        directory.mkdir()
        monkeypatch.setattr(economics, variable, directory)
    scaling = tmp_path / "scaling.pkl"
    scaling.write_bytes(b"fixture")
    monkeypatch.setattr(economics, "CSWIM_ECON_PKL", scaling)
    monkeypatch.setattr(economics, "_build_leontief", lambda directory: (
        ["sector"], np.eye(1), np.array([365.2425]),
    ))
    monkeypatch.setattr(economics, "load_substation_economics", lambda directory: pd.DataFrame({
        "sub_id": ["a", "b", "c"], "POP20": [100.0, 200.0, 300.0],
    }))
    return candidate, live


def test_candidate_pipeline_keeps_live_artifacts_and_reports_rate_coverage(candidate_inputs):
    candidate, live = candidate_inputs
    assert costs.main(output_dir=candidate) == 0
    assert losses.main(hotspots_dir=candidate) == 0
    assert economics.main(hotspots_dir=candidate) == 0
    assert export.main(output_path=candidate / "validation_contract.json", producer_state={}) == 0

    scalars = pd.read_parquet(candidate / "edr_scalars.parquet").set_index("hazard")
    assert set(scalars.index) == set(HAZARD_CONFIG) | {"geomag"}
    for hazard in ("hail", "tornado"):
        for scope in ("sub", "line"):
            assert scalars.loc[hazard, f"{scope}_damage_coverage_fraction"] == 1.0
            assert scalars.loc[hazard, f"{scope}_annualized_proxy_coverage_fraction"] == 2 / 3
            assert scalars.loc[hazard, f"{scope}_annualized_proxy_missing_asset_count"] == 1
    for hazard in ("earthquake", "flood", "fzg", "geomag"):
        assert pd.isna(scalars.loc[hazard, "sub_annualized_proxy_coverage_fraction"])
    saved_lines = pd.read_parquet(candidate / "lines_edr.parquet").set_index("name")
    source_costs = pd.read_parquet(candidate / "lines_cost.parquet").set_index("name")
    for hazard in ("hail", "tornado"):
        proxy = f"annualized_proxy_{hazard}_usd_per_year"
        assert pd.isna(saved_lines.loc["la", proxy])
        assert saved_lines.loc["lb", proxy] == 0.0
        expected = saved_lines.loc["lc", f"edr_{hazard}"] * source_costs.loc["lc", "replacement_cost_usd"] * 0.2
        assert saved_lines.loc["lc", proxy] == pytest.approx(expected)
    economic = pd.read_parquet(candidate / "io_scalars.parquet")
    assert set(economic["hazard"]) == set(HAZARD_REGISTRY)
    assert set(economic["economic_result_kind"]) == {"scenario_economic_loss"}
    contract = json.loads((candidate / "validation_contract.json").read_text())
    assert contract["risk_contract_version"] == "2.2.0"
    assert all(item["substation_artifact_sha256"] for item in contract["hazards"].values())
    assert all(path.read_bytes() == b"preserved" for path in live.iterdir())

    expected_scalars = scalars.sort_index()
    expected_lines = saved_lines.sort_index()
    for path in (*losses._hazard_input_paths(candidate), candidate / "subs_cost.parquet", candidate / "lines_cost.parquet"):
        frame = gpd.read_parquet(path).iloc[::-1].reset_index(drop=True)
        frame.to_parquet(path)
    assert losses.main(force=True, hotspots_dir=candidate) == 0
    actual_lines = pd.read_parquet(candidate / "lines_edr.parquet").set_index("name").sort_index()
    actual_scalars = pd.read_parquet(candidate / "edr_scalars.parquet").set_index("hazard").sort_index()
    pd.testing.assert_frame_equal(actual_lines.drop(columns="geometry"), expected_lines.drop(columns="geometry"))
    pd.testing.assert_frame_equal(actual_scalars, expected_scalars)
    assert all(path.read_bytes() == b"preserved" for path in live.iterdir())


def test_missing_candidate_costs_do_not_fall_back_to_live_files(candidate_inputs, tmp_path):
    candidate, live = candidate_inputs
    with pytest.raises(FileNotFoundError, match="subs_cost.parquet missing"):
        losses.main(force=True, hotspots_dir=candidate)
    assert not (candidate / "subs_edr.parquet").exists()
    assert all(path.read_bytes() == b"preserved" for path in live.iterdir())


def test_missing_population_prevents_candidate_economic_publication(candidate_inputs, monkeypatch):
    candidate, live = candidate_inputs
    affected = gpd.GeoDataFrame(
        {"SS_ID": ["b"], "failure_mode": ["direct"]},
        geometry=[Point(-81, 31)], crs="EPSG:4326",
    )
    for path in economics._affected_input_paths(candidate):
        affected.to_parquet(path)
    monkeypatch.setattr(economics, "load_substation_economics", lambda directory: pd.DataFrame({
        "sub_id": ["a"], "POP20": [100.0],
    }))

    with pytest.raises(ValueError, match=r"earthquake affected substations missing POP20: \['b'\]"):
        economics.main(hotspots_dir=candidate)

    assert not (candidate / "io_scalars.parquet").exists()
    assert not (candidate / "io_sector.parquet").exists()
    assert not (candidate / "econ.manifest.json").exists()
    assert all(path.read_bytes() == b"preserved" for path in live.iterdir())


def test_population_variant_routes_outputs_and_keeps_incomplete_totals_null(candidate_inputs, tmp_path, monkeypatch):
    candidate, live = candidate_inputs
    affected = gpd.GeoDataFrame(
        {"SS_ID": ["a", "b"], "failure_mode": ["direct", "indirect"]},
        geometry=[Point(-80, 30), Point(-81, 31)], crs=4326,
    )
    for path in economics._affected_input_paths(candidate):
        affected.to_parquet(path)
    population = gpd.GeoDataFrame({
        "SS_ID": ["a", "b", "c"], "POP20": [100.0, np.nan, 500.0],
        "allocation_method": ["area"] * 3,
    }, geometry=[Point(-80, 30), Point(-81, 31), Point(-82, 32)], crs=4326)
    population_file = tmp_path / "population.parquet"
    population.to_parquet(population_file)
    monkeypatch.setattr(economics, "load_population_allocation", lambda path, allow_incomplete: population.assign(sub_id=population.SS_ID))
    output_dir = tmp_path / "economic_variant"
    monkeypatch.setattr(economics, "_artifacts", lambda directory, **kwargs: ArtifactSet(
        producer="econ", outputs=economics._output_paths(kwargs["output_dir"]),
        dependencies=(*economics._affected_input_paths(directory), kwargs["population_file"]), root=tmp_path,
    ))

    assert economics.main(hotspots_dir=candidate, population_file=population_file,
                           output_dir=output_dir, missing_population_policy="propagate_null") == 0

    result = pd.read_parquet(output_dir / "io_scalars.parquet")
    assert result.total_loss_usd_millions_per_day.isna().all()
    assert result.pop_affected_people.isna().all()
    assert not result.population_estimate_complete.any()
    assert result.covered_pop_affected_people.eq(100.0).all()
    np.testing.assert_allclose(result.covered_total_loss_usd_millions_per_day, 1 / 6)
    assert not (candidate / "io_scalars.parquet").exists()
    assert (output_dir / "econ.manifest.json").is_file()
    assert all(path.read_bytes() == b"preserved" for path in live.iterdir())


@pytest.mark.parametrize("module,option,argument", [
    (costs, "--output-dir", "output_dir"),
    (losses, "--hotspots-dir", "hotspots_dir"),
    (economics, "--hotspots-dir", "hotspots_dir"),
])
def test_derived_stage_cli_forwards_the_candidate_path(module, option, argument, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(module, "main", lambda **kwargs: calls.append(kwargs) or 0)
    monkeypatch.setattr(sys, "argv", [module.__file__, option, str(tmp_path)])
    with pytest.raises(SystemExit) as outcome:
        module.cli()
    assert outcome.value.code == 0
    assert calls == [{"force": False, argument: tmp_path}]
