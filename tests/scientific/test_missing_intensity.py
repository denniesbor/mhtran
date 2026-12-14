# Role: verify unknown intensity remains unknown through damage aggregation
# Author: Dennies Bor
# Description: distinguishes missing values from genuine zero intensity using
#              compact fragility fixtures and temporary wind Parquet inputs.

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point

import scripts.fragility as producer
from utils.fragility import FRAGILITY
from utils.fragility import HAZARD_CONFIG
from utils.fragility import compute_edr
from utils.fragility import expected_damage_ratio


@pytest.mark.parametrize("asset_class,hazard", sorted(FRAGILITY))
@pytest.mark.parametrize("intensity", [None, np.nan, pd.NA])
def test_missing_intensity_is_not_zero_damage(
    asset_class: str,
    hazard: str,
    intensity: float | None,
) -> None:
    assert pd.isna(compute_edr(intensity, asset_class, hazard))


@pytest.mark.parametrize("asset_class,hazard", sorted(FRAGILITY))
def test_genuine_zero_intensity_retains_zero_damage(
    asset_class: str,
    hazard: str,
) -> None:
    assert compute_edr(0.0, asset_class, hazard) == 0.0


@pytest.mark.parametrize("asset_class,hazard", sorted(FRAGILITY))
def test_known_intensity_retains_preceding_damage_formula(
    asset_class: str,
    hazard: str,
) -> None:
    model = FRAGILITY[(asset_class, hazard)]
    if model["type"] == "lookup":
        for intensity, expected in model["dr_lookup"].items():
            assert compute_edr(intensity, asset_class, hazard) == expected
    else:
        for intensity in model["theta"]:
            assert compute_edr(intensity, asset_class, hazard) == (
                expected_damage_ratio(intensity, model)
            )


@pytest.mark.parametrize("hazard", ["wind", "hail", "tornado", "fzg"])
def test_missing_intensity_propagates_through_loss_classification(
    hazard: str,
) -> None:
    config = HAZARD_CONFIG[hazard]
    frame = pd.DataFrame(
        {
            f"edr_{hazard}": [compute_edr(np.nan, "sub_hv", hazard)],
            "replacement_cost_usd": [1_000_000.0],
        }
    )
    if config["rate_col"] is not None:
        frame[config["rate_col"]["sub"]] = 0.0

    columns = producer._add_loss_columns(frame, hazard, config)

    assert frame[list(columns)].isna().all().all()


@pytest.mark.parametrize("dtype", ["float64", "Float64"])
@pytest.mark.parametrize(
    "values,expected,coverage,missing",
    [
        ([np.nan, np.nan], np.nan, 0.0, 2),
        ([0.0, 0.0], 0.0, 1.0, 0),
        ([0.0, np.nan], 0.0, 0.5, 1),
        ([10.0, np.nan, 20.0], 30.0, 2.0 / 3.0, 1),
        ([], np.nan, np.nan, 0),
    ],
)
def test_aggregation_distinguishes_missing_zero_and_partial_support(
    dtype: str,
    values: list[float],
    expected: float,
    coverage: float,
    missing: int,
) -> None:
    frame = pd.DataFrame({"damage": pd.Series(values, dtype=dtype)})
    actual = producer._sum_metric(frame, "damage")
    actual_coverage, actual_missing = producer._metric_coverage(frame, "damage")

    if pd.isna(expected):
        assert pd.isna(actual)
    else:
        assert actual == expected
    if pd.isna(coverage):
        assert pd.isna(actual_coverage)
    else:
        assert actual_coverage == coverage
    assert actual_missing == missing


def test_masked_aggregation_does_not_invent_damage_for_empty_support() -> None:
    frame = pd.DataFrame({"damage": [0.0, np.nan, 5.0]})

    assert pd.isna(producer._sum_metric(frame, "damage", pd.Series([False] * 3)))
    assert pd.isna(
        producer._sum_metric(frame, "damage", pd.Series([False, True, False]))
    )
    assert producer._sum_metric(
        frame, "damage", pd.Series([True, True, False])
    ) == 0.0


@pytest.fixture
def wind_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, pd.DataFrame, gpd.GeoDataFrame]:
    subs = gpd.GeoDataFrame(
        {
            "SS_ID": ["missing", "zero", "known"],
            "pe_1pct_maxwind_ms": [np.nan, 0.0, 100.0],
            "geometry": [Point(-80.0, 30.0)] * 3,
        },
        crs="EPSG:4326",
    )
    lines = gpd.GeoDataFrame(
        {
            "name": ["missing-line", "zero-line", "known-line"],
            "wind_mean": [np.nan, 0.0, 100.0],
            "geometry": [Point(-80.0, 30.0)] * 3,
        },
        crs="EPSG:4326",
    )
    subs.to_parquet(tmp_path / "subs_wind.parquet")
    lines.to_parquet(tmp_path / "lines_wind.parquet")
    subs_cost = subs.drop(columns="pe_1pct_maxwind_ms").copy()
    subs_cost["asset_class"] = "sub_hv"
    subs_cost["volt_snap"] = 230
    subs_cost["replacement_cost_usd"] = [1_000_000.0, 2_000_000.0, 3_000_000.0]
    lines_cost = lines.drop(columns="wind_mean").copy()
    lines_cost["volt_snap"] = 230
    lines_cost["replacement_cost_usd"] = [4_000_000.0, 5_000_000.0, 6_000_000.0]
    mapping = pd.DataFrame(
        {"SS_ID": subs["SS_ID"], "line_name": lines["name"]}
    )
    monkeypatch.setattr(producer, "HOTSPOTS_DIR", tmp_path)
    return subs_cost.iloc[::-1], lines_cost.iloc[::-1], mapping, subs


def test_wind_pipeline_preserves_unknowns_and_reports_partial_damage(
    wind_inputs: tuple,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(producer.log, "propagate", True)
    result = producer._run_hazard("wind", HAZARD_CONFIG["wind"], *wind_inputs)

    for scope, key, unknown, zero, known, cost in (
        ("sub", "SS_ID", "missing", "zero", "known", 3_000_000.0),
        ("line", "name", "missing-line", "zero-line", "known-line", 6_000_000.0),
    ):
        frame = result["subs" if scope == "sub" else "lines"].set_index(key)
        for column in (
            "edr_wind", "damage_wind_usd", "annualized_proxy_wind_usd_per_year"
        ):
            assert pd.isna(frame.loc[unknown, column])
            assert frame.loc[zero, column] == 0.0
            assert frame.loc[known, column] > 0.0
        assert frame["aal_wind_usd_per_year"].isna().all()
        assert frame["edd_wind_usd_per_day"].isna().all()
        asset_class = "sub_hv" if scope == "sub" else "line"
        expected = compute_edr(100.0, asset_class, "wind") * cost
        assert result[f"{scope}_damage_usd"] == expected
        assert result[f"{scope}_annualized_proxy_usd_per_year"] == expected / 100.0
        assert result[f"{scope}_damage_coverage_fraction"] == 2.0 / 3.0
        assert result[f"{scope}_damage_missing_asset_count"] == 1
        assert result[f"mean_edr_{scope}"] == frame["edr_wind"].mean()
    assert set(result["affected_subs"]["SS_ID"]) == {"known"}
    assert "partial" in caplog.text
    assert "1 of 3" in caplog.text


@pytest.mark.parametrize("intensity", [np.nan, 0.0])
def test_wind_pipeline_distinguishes_all_missing_from_all_zero(
    wind_inputs: tuple,
    tmp_path: Path,
    intensity: float,
) -> None:
    for stem, column in (
        ("subs_wind", "pe_1pct_maxwind_ms"),
        ("lines_wind", "wind_mean"),
    ):
        path = tmp_path / f"{stem}.parquet"
        frame = gpd.read_parquet(path)
        frame[column] = intensity
        frame.to_parquet(path)

    result = producer._run_hazard("wind", HAZARD_CONFIG["wind"], *wind_inputs)

    for scope in ("sub", "line"):
        for field in ("damage_usd", "annualized_proxy_usd_per_year"):
            value = result[f"{scope}_{field}"]
            if pd.isna(intensity):
                assert pd.isna(value)
            else:
                assert value == 0.0
        assert result[f"{scope}_damage_coverage_fraction"] == (
            0.0 if pd.isna(intensity) else 1.0
        )
        assert result[f"{scope}_damage_missing_asset_count"] == (
            3 if pd.isna(intensity) else 0
        )
    assert result["affected_subs"].empty


@pytest.mark.parametrize("scope", ["sub", "line"])
def test_wind_pipeline_rejects_missing_intensity_column(
    wind_inputs: tuple,
    tmp_path: Path,
    scope: str,
) -> None:
    config = HAZARD_CONFIG["wind"]
    stem = config["subs_file" if scope == "sub" else "lines_file"]
    column = config[f"{scope}_im_col"]
    path = tmp_path / f"{stem}.parquet"
    gpd.read_parquet(path).drop(columns=column).to_parquet(path)

    with pytest.raises(ValueError, match=column) as error:
        producer._run_hazard("wind", config, *wind_inputs)

    assert str(path) in str(error.value)


def test_tornado_transform_preserves_missing_intensity_and_valid_ef_zero(
    wind_inputs: tuple,
    tmp_path: Path,
) -> None:
    config = {
        **HAZARD_CONFIG["tornado"],
        "subs_file": "subs_wind",
        "lines_file": "lines_wind",
        "sub_im_col": "pe_1pct_maxwind_ms",
        "line_im_col": "wind_mean",
    }
    for stem, column in (
        ("subs_wind", "pe_1pct_maxwind_ms"),
        ("lines_wind", "wind_mean"),
    ):
        path = tmp_path / f"{stem}.parquet"
        frame = gpd.read_parquet(path)
        frame[column] = [np.nan, 0.0, 5.0]
        frame[config["rate_col"]["sub"]] = [0.0, 0.2, 0.2]
        frame.to_parquet(path)

    result = producer._run_hazard("tornado", config, *wind_inputs)

    for group in ("subs", "lines"):
        frame = result[group]
        assert pd.isna(frame.loc[0, "im_tornado"])
        assert pd.isna(frame.loc[0, "damage_tornado_usd"])
        assert pd.isna(frame.loc[0, "annualized_proxy_tornado_usd_per_year"])
        assert frame.loc[1, "im_tornado"] == 29
        assert frame.loc[1, "edr_tornado"] > 0.0


def test_saved_fragility_outputs_preserve_nulls_and_damage_coverage(
    wind_inputs: tuple,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    subs_cost, lines_cost, mapping, subs = wind_inputs
    subs_cost.to_parquet(tmp_path / "subs_cost.parquet")
    lines_cost.to_parquet(tmp_path / "lines_cost.parquet")
    geomag = subs.loc[subs["SS_ID"] == "known", ["SS_ID", "geometry"]].copy()
    geomag["mean_failure_prob"] = 0.5
    geomag["failure_mode"] = "direct"
    geomag.to_parquet(tmp_path / "affected_subs_geomag_100yr.parquet")
    monkeypatch.setattr(producer, "HAZARD_CONFIG", {"wind": HAZARD_CONFIG["wind"]})
    monkeypatch.setattr(producer, "load_subs", lambda: subs)
    monkeypatch.setattr(producer, "_build_sub_line_map", lambda _: mapping)
    manifest_calls = []
    monkeypatch.setattr(
        producer,
        "_artifacts",
        lambda directory: SimpleNamespace(write_manifest=lambda: manifest_calls.append(True)),
    )
    for variable, filename in (
        ("SUBS_OUT", "subs_edr.parquet"),
        ("LINES_OUT", "lines_edr.parquet"),
        ("SCALAR_OUT", "edr_scalars.parquet"),
    ):
        monkeypatch.setattr(producer, variable, tmp_path / filename)

    assert producer.main(force=True) == 0

    scalars = pd.read_parquet(tmp_path / "edr_scalars.parquet").set_index("hazard")
    assert scalars.loc["wind", "schema_version"] == "2.2.0"
    for scope, filename, key, unknown, zero in (
        ("sub", "subs_edr.parquet", "SS_ID", "missing", "zero"),
        ("line", "lines_edr.parquet", "name", "missing-line", "zero-line"),
    ):
        frame = pd.read_parquet(tmp_path / filename).set_index(key)
        assert pd.isna(frame.loc[unknown, "damage_wind_usd"])
        assert pd.isna(frame.loc[unknown, "annualized_proxy_wind_usd_per_year"])
        assert frame.loc[zero, "damage_wind_usd"] == 0.0
        assert scalars.loc["wind", f"{scope}_damage_coverage_fraction"] == 2.0 / 3.0
        assert scalars.loc["wind", f"{scope}_damage_missing_asset_count"] == 1
        assert pd.isna(scalars.loc["geomag", f"{scope}_damage_coverage_fraction"])
    affected = pd.read_parquet(tmp_path / "affected_subs_wind.parquet")
    assert set(affected["SS_ID"]) == {"known"}
    assert manifest_calls == [True]
