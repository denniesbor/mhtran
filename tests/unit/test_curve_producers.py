# Role: verify complete hazard-curve producer boundaries
# Author: Dennies Bor
# Description: checks canonical curve schemas, seismic loading, nearest-point
#              assignment, and conservative flood line coverage.

from __future__ import annotations

import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString
from shapely.geometry import Point

import scripts.hazard_flood as hazard_flood
import scripts.hazard_seismic as hazard_seismic
import utils.load_data as load_data
from utils import ArtifactSet
from utils import EARTHQUAKE_PGA_LEVELS_G
from utils import FLOOD_RETURN_PERIODS_YEARS
from utils import earthquake_line_rate_column
from utils import earthquake_pga_rate_column
from utils import flood_depth_column
from utils import flood_line_depth_column
from utils import nearest_values_from_points


def test_curve_schema_covers_every_approved_level() -> None:
    point_rate_columns = tuple(
        earthquake_pga_rate_column(level)
        for level in EARTHQUAKE_PGA_LEVELS_G
    )
    line_rate_columns = tuple(
        earthquake_line_rate_column(level)
        for level in EARTHQUAKE_PGA_LEVELS_G
    )
    point_depth_columns = tuple(
        flood_depth_column(period)
        for period in FLOOD_RETURN_PERIODS_YEARS
    )
    line_depth_columns = tuple(
        flood_line_depth_column(period)
        for period in FLOOD_RETURN_PERIODS_YEARS
    )

    assert len(point_rate_columns) == 20
    assert len(set(point_rate_columns)) == 20
    assert len(line_rate_columns) == 20
    assert point_rate_columns[0].endswith("_0p00233_g_per_year")
    assert line_rate_columns[-1].endswith("_5p17_g_per_year")
    assert point_depth_columns == (
        "flood_depth_rp_2_m",
        "flood_depth_rp_5_m",
        "flood_depth_rp_10_m",
        "flood_depth_rp_25_m",
        "flood_depth_rp_50_m",
        "flood_depth_rp_100_m",
        "flood_depth_rp_250_m",
        "flood_depth_rp_500_m",
        "flood_depth_rp_1000_m",
    )
    assert len(line_depth_columns) == 9


def test_nearest_point_assignment_reuses_one_spatial_match() -> None:
    source = gpd.GeoDataFrame(
        {
            "rate_a": [0.5, 0.1],
            "rate_b": [0.05, 0.01],
        },
        geometry=[Point(0, 0), Point(10, 0)],
        crs="EPSG:4326",
    )
    target = gpd.GeoDataFrame(
        {"asset_id": [1, 2]},
        geometry=[Point(1, 0), Point(9, 0)],
        crs="EPSG:4326",
    )

    result = nearest_values_from_points(
        target,
        source,
        {"rate_a": "curve_a", "rate_b": "curve_b"},
    )

    assert result["curve_a"].tolist() == [0.5, 0.1]
    assert result["curve_b"].tolist() == [0.05, 0.01]


@pytest.mark.parametrize("extract", [False, True])
def test_seismic_curve_loader_validates_and_renames_levels(
    tmp_path,
    monkeypatch,
    extract,
) -> None:
    pga_dir = (
        tmp_path
        / "seismic"
        / "hazard_output_CONUS"
        / "vs30-760"
        / "PGA"
    )
    pga_dir.mkdir(parents=True)
    curve_data = {"lon": [-100.0, -99.0], "lat": [40.0, 41.0]}
    rates = np.geomspace(1.0, 1e-8, len(EARTHQUAKE_PGA_LEVELS_G))
    for index, level in enumerate(EARTHQUAKE_PGA_LEVELS_G):
        curve_data[str(level)] = [rates[index], rates[index] / 2]
    pd.DataFrame(curve_data).to_csv(pga_dir / "curves.csv", index=False)
    pd.DataFrame(
        {
            "lon": [-100.0, -99.0],
            "lat": [40.0, 41.0],
            "475": [0.2, 0.3],
        }
    ).to_csv(pga_dir / "map.csv", index=False)
    monkeypatch.setattr(load_data, "HAZARDS_DIR", tmp_path)

    def reject_reextraction(*args):
        pytest.fail("prepared PGA sources must not be overwritten by extraction")

    monkeypatch.setattr(load_data, "_unzip_if_needed", reject_reextraction)
    result = load_data.load_seismic_pga_curves(extract=extract)

    rate_columns = [
        earthquake_pga_rate_column(level)
        for level in EARTHQUAKE_PGA_LEVELS_G
    ]
    assert result.crs.to_epsg() == 4326
    assert result["pga_475"].tolist() == [0.2, 0.3]
    assert result[rate_columns].notna().all().all()
    assert (np.diff(result[rate_columns], axis=1) < 0).all()


def test_flood_line_curve_requires_complete_node_coverage() -> None:
    data = {"line_id": [10, 10, 20]}
    for index, period in enumerate(FLOOD_RETURN_PERIODS_YEARS):
        data[flood_depth_column(period)] = [
            float(index),
            float(index + 2),
            float(index + 1),
        ]
    data[flood_depth_column(25)][2] = np.nan
    nodes = gpd.GeoDataFrame(
        data,
        geometry=[Point(0, 0), Point(1, 0), Point(2, 0)],
        crs="EPSG:4326",
    )

    hazard_flood._validate_depth_curve(nodes, label="test nodes")
    line_curve = hazard_flood._mean_node_depths(nodes)

    assert line_curve.loc[10, "flood_curve_node_coverage_fraction"] == 1.0
    assert line_curve.loc[20, "flood_curve_node_coverage_fraction"] == 0.0
    assert line_curve.loc[10, flood_line_depth_column(2)] == 1.0
    assert line_curve.loc[
        20,
        [
            flood_line_depth_column(period)
            for period in FLOOD_RETURN_PERIODS_YEARS
        ],
    ].isna().all()

    invalid = nodes.copy()
    invalid.loc[0, flood_depth_column(25)] = -1.0
    with pytest.raises(ValueError, match="invalid flood depths"):
        hazard_flood._validate_depth_curve(invalid, label="test nodes")


@pytest.mark.parametrize("producer", [hazard_seismic, hazard_flood])
def test_candidate_manifest_uses_the_requested_output_directory(
    producer,
    tmp_path,
) -> None:
    outputs = producer._output_paths(tmp_path)
    artifacts = (
        producer._artifacts("river", outputs)
        if producer is hazard_flood else producer._artifacts(outputs)
    )

    assert artifacts.outputs == outputs
    assert artifacts.manifest_path.parent == tmp_path
    assert producer._output_paths(None) == (producer.SUBS_OUT, producer.LINES_OUT)


@pytest.mark.parametrize("producer", [hazard_seismic, hazard_flood])
def test_curve_candidate_preserves_live_files_and_caches_only_its_outputs(
    producer,
    tmp_path,
    monkeypatch,
) -> None:
    live = tmp_path / "live"
    live.mkdir()
    for constant in ("SUBS_OUT", "LINES_OUT"):
        path = live / getattr(producer, constant).name
        path.write_bytes(b"preserved live artifact")
        monkeypatch.setattr(producer, constant, path)
    monkeypatch.setattr(producer, "HOTSPOTS_DIR", live)
    candidate = tmp_path / "candidate"
    subs = gpd.GeoDataFrame(
        {"SS_ID": ["sub_b", "sub_a"]},
        geometry=[Point(0, 0), Point(10, 0)],
        crs="EPSG:5070",
    )
    nodes = gpd.GeoDataFrame(
        {"line_id": [19, 7]},
        geometry=[Point(0, 0), Point(10, 0)],
        crs=subs.crs,
    )
    lines = gpd.GeoDataFrame(
        {"name": ["line_b", "line_a", "line_without_nodes"]},
        index=[19, 7, 32],
        geometry=[
            LineString([(0, 0), (1, 0)]),
            LineString([(10, 0), (11, 0)]),
            LineString([(20, 0), (21, 0)]),
        ],
        crs=subs.crs,
    )
    monkeypatch.setattr(producer, "load_subs", lambda: subs.copy())
    monkeypatch.setattr(producer, "load_nodes", lambda: nodes.copy())
    monkeypatch.setattr(producer, "load_lines", lambda: lines.copy())

    def artifacts_for_outputs(outputs):
        return ArtifactSet(
            producer=Path(producer.__file__).stem,
            outputs=outputs,
            dependencies=(),
            root=tmp_path,
        )

    if producer is hazard_seismic:
        source = subs.copy()
        source["pga_475"] = [0.1, 0.2]
        for index, level in enumerate(EARTHQUAKE_PGA_LEVELS_G):
            source[earthquake_pga_rate_column(level)] = [
                0.5 ** (index + 1), 0.25 ** (index + 1),
            ]
        monkeypatch.setattr(producer, "load_seismic_pga_curves", lambda: source)
        monkeypatch.setattr(producer, "_artifacts", artifacts_for_outputs)
    else:
        monkeypatch.setattr(
            producer, "_artifacts", lambda kind, outputs: artifacts_for_outputs(outputs),
        )
        monkeypatch.setattr(producer, "_load_curve_rasters", lambda kind: ({}, subs.crs))

        def sample_curve(points, paths):
            result = points.copy()
            for index, period in enumerate(FLOOD_RETURN_PERIODS_YEARS):
                result[flood_depth_column(period)] = [index / 10, index / 5]
            return result

        monkeypatch.setattr(producer, "_sample_depth_curve", sample_curve)

    assert producer.main(output_dir=candidate) == 0
    sub_path, line_path = producer._output_paths(candidate)
    assert gpd.read_parquet(sub_path)["SS_ID"].tolist() == ["sub_b", "sub_a"]
    line_result = gpd.read_parquet(line_path)
    assert line_result["name"].tolist() == ["line_b", "line_a", "line_without_nodes"]
    curve_columns = (
        [earthquake_line_rate_column(level) for level in EARTHQUAKE_PGA_LEVELS_G]
        if producer is hazard_seismic else
        [flood_line_depth_column(period) for period in FLOOD_RETURN_PERIODS_YEARS]
    )
    assert line_result.loc[32, curve_columns].isna().all()
    assert line_result.loc[[19, 7], curve_columns].notna().all().all()
    artifacts = artifacts_for_outputs((sub_path, line_path))
    manifest = json.loads(artifacts.manifest_path.read_text())
    assert {record["path"] for record in manifest["outputs"]} == {
        path.relative_to(tmp_path).as_posix() for path in (sub_path, line_path)
    }

    def reject_source_reload():
        pytest.fail("a current candidate should not reload source data")

    monkeypatch.setattr(producer, "load_subs", reject_source_reload)
    assert producer.main(output_dir=candidate) == 0
    assert all(path.read_bytes() == b"preserved live artifact" for path in live.iterdir())


@pytest.mark.parametrize("producer", [hazard_seismic, hazard_flood])
def test_curve_cli_passes_the_candidate_directory(producer, tmp_path, monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(producer, "main", lambda **kwargs: calls.append(kwargs) or 0)
    monkeypatch.setattr(sys, "argv", [producer.__file__, "--output-dir", str(tmp_path)])

    with pytest.raises(SystemExit) as result:
        producer.cli()

    assert result.value.code == 0
    assert calls[0]["output_dir"] == tmp_path
    assert calls[0]["force"] is False


@pytest.mark.parametrize("period", FLOOD_RETURN_PERIODS_YEARS)
@pytest.mark.parametrize("digits", [4, 5])
def test_flood_loader_matches_the_exact_return_period(tmp_path, monkeypatch, period, digits) -> None:
    source = tmp_path / f"inunriver_historical_WATCH_1980_rp{period:0{digits}d}.tif"
    source.touch()
    (tmp_path / f"inunriver_historical_WATCH_1980_rp{period * 10:05d}.tif").touch()
    monkeypatch.setattr(load_data, "AQUEDUCT_DIR", tmp_path)

    assert load_data.load_aqueduct_rp(return_period=period) == source


def test_flood_loader_rejects_ambiguous_source_vintages(tmp_path, monkeypatch) -> None:
    for model in ("WATCH", "OTHER"):
        (tmp_path / f"inunriver_historical_{model}_1980_rp00100.tif").touch()
    monkeypatch.setattr(load_data, "AQUEDUCT_DIR", tmp_path)

    with pytest.raises(ValueError, match="ambiguous Aqueduct river return period 100"):
        load_data.load_aqueduct_rp()


def test_flood_loader_does_not_substitute_another_period_or_kind(tmp_path, monkeypatch) -> None:
    (tmp_path / "inunriver_historical_WATCH_1980_rp01000.tif").touch()
    (tmp_path / "inuncoast_historical_WATCH_1980_rp00100.tif").touch()
    monkeypatch.setattr(load_data, "AQUEDUCT_DIR", tmp_path)

    with pytest.raises(FileNotFoundError, match="no Aqueduct river raster for return period 100"):
        load_data.load_aqueduct_rp()
