# Role: verify economic input and population boundaries
# Author: Dennies Bor
# Description: uses compact tables to reject invalid totals, missing population,
#              and incomplete tile schemas before economic loss is calculated.

from __future__ import annotations

import pickle
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point

import scripts.econ as econ


def _model_inputs() -> tuple[list[str], np.ndarray, np.ndarray]:
    return ["sector"], np.eye(1), np.array([100.0])


def test_nonpositive_population_total_is_rejected() -> None:
    sectors, leontief, consumption = _model_inputs()
    affected = pd.DataFrame(columns=["SS_ID", "failure_mode"])
    sub_econ = pd.DataFrame(columns=["sub_id", "POP20"])

    with pytest.raises(ValueError, match="population total must be positive"):
        econ._run_hazard_io(
            "flood",
            "scenario",
            affected,
            sub_econ,
            sectors,
            leontief,
            consumption,
            0.0,
        )


def test_affected_substation_without_population_is_rejected() -> None:
    sectors, leontief, consumption = _model_inputs()
    affected = pd.DataFrame(
        {"SS_ID": ["missing"], "failure_mode": ["direct"]}
    )
    sub_econ = pd.DataFrame({"sub_id": ["known"], "POP20": [100.0]})

    with pytest.raises(ValueError, match=r"missing POP20: \['missing'\]"):
        econ._run_hazard_io(
            "flood",
            "scenario",
            affected,
            sub_econ,
            sectors,
            leontief,
            consumption,
            100.0,
        )


def test_economic_tiles_require_stable_substation_identifier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "tile_1.gpkg").write_text("fixture", encoding="utf-8")
    tile = gpd.GeoDataFrame(
        {"POP20": [100.0], "geometry": [Point(0, 0)]},
        crs="EPSG:4326",
    )
    monkeypatch.setattr(econ.gpd, "read_file", lambda path: tile)
    scaling_path = tmp_path / "scaling.pkl"
    scaling_path.write_bytes(b"fixture")

    with pytest.raises(ValueError, match="missing sub_id or name"):
        econ.load_substation_economics(tmp_path, scaling_path)


def test_economic_tiles_require_population_field(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "tile_1.gpkg").write_text("fixture", encoding="utf-8")
    tile = gpd.GeoDataFrame(
        {"sub_id": ["1"], "geometry": [Point(0, 0)]},
        crs="EPSG:4326",
    )
    monkeypatch.setattr(econ.gpd, "read_file", lambda path: tile)
    scaling_path = tmp_path / "scaling.pkl"
    scaling_path.write_bytes(b"fixture")

    with pytest.raises(ValueError, match="missing POP20"):
        econ.load_substation_economics(tmp_path, scaling_path)

def test_economic_scaling_input_is_required(tmp_path: Path) -> None:
    tiles_dir = tmp_path / "tiles"
    tiles_dir.mkdir()

    with pytest.raises(FileNotFoundError, match="required C-SWIM"):
        econ.load_substation_economics(tiles_dir, tmp_path / "missing.pkl")


def test_economic_tiles_are_rescaled_to_cswim_totals(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "tile_1.gpkg").write_text("fixture", encoding="utf-8")
    tile = gpd.GeoDataFrame(
        {
            "sub_id": ["1"],
            "POP20": [50.0],
            "GDP_AGR": [5.0],
            "geometry": [Point(0, 0)],
        },
        crs="EPSG:4326",
    )
    monkeypatch.setattr(econ.gpd, "read_file", lambda path: tile)

    zcta = pd.DataFrame({"POP20": [100.0], "GDP_AGR": [20.0]})
    scaling_path = tmp_path / "scaling.pkl"
    with scaling_path.open("wb") as destination:
        pickle.dump((None, None, None, zcta, None), destination)

    scaled = econ.load_substation_economics(tmp_path, scaling_path)

    assert scaled["POP20"].sum() == pytest.approx(100.0)
    assert scaled["GDP_AGR"].sum() == pytest.approx(20.0)


def test_daily_economic_loss_uses_shared_year_length() -> None:
    affected = pd.DataFrame(
        {"SS_ID": ["1"], "failure_mode": ["direct"]}
    )
    sub_econ = pd.DataFrame({"sub_id": ["1"], "POP20": [100.0]})

    result = econ._run_hazard_io(
        "flood",
        "100 year return period",
        affected,
        sub_econ,
        ["sector"],
        np.eye(1),
        np.array([econ.DAYS_PER_YEAR]),
        100.0,
    )

    assert result["direct_loss"] == pytest.approx(1.0)
    assert result["total_loss"] == pytest.approx(1.0)


def _scaling_fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    column: str,
    observed: list,
    target: list,
) -> Path:
    (tmp_path / "tile_1.gpkg").write_text("fixture", encoding="utf-8")
    tile = gpd.GeoDataFrame(
        {
            "sub_id": ["1"] * len(observed),
            "POP20": [50.0] * len(observed),
            column: observed,
            "geometry": [Point(0, 0)] * len(observed),
        },
        crs="EPSG:4326",
    )
    monkeypatch.setattr(econ.gpd, "read_file", lambda path: tile.copy())
    zcta = pd.DataFrame({"POP20": [100.0] * len(target), column: target})
    scaling_path = tmp_path / "scaling.pkl"
    with scaling_path.open("wb") as destination:
        pickle.dump((None, None, None, zcta), destination)
    return scaling_path


@pytest.mark.parametrize("column", ["EST_G", "GDP_AGR"])
def test_explicit_zeros_in_both_economic_inputs_are_preserved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    column: str,
) -> None:
    scaling_path = _scaling_fixture(tmp_path, monkeypatch, column, [0.0, 0.0], [0.0])

    result = econ.load_substation_economics(tmp_path, scaling_path)

    assert result[column].tolist() == [0.0]
    assert result["POP20"].tolist() == [100.0]


@pytest.mark.parametrize("observed,target", [(0.0, 1.0), (1.0, 0.0)])
def test_zero_and_positive_economic_totals_cannot_be_rescaled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    observed: float,
    target: float,
) -> None:
    scaling_path = _scaling_fixture(tmp_path, monkeypatch, "EST_G", [observed], [target])

    with pytest.raises(ValueError, match="EST_G must be positive"):
        econ.load_substation_economics(tmp_path, scaling_path)


def test_population_cannot_use_the_supplied_zero_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scaling_path = _scaling_fixture(tmp_path, monkeypatch, "POP20", [0.0], [0.0])

    with pytest.raises(ValueError, match="POP20 must be positive"):
        econ.load_substation_economics(tmp_path, scaling_path)


@pytest.mark.parametrize("source", ["tile", "zcta"])
@pytest.mark.parametrize("invalid", [None, np.nan, np.inf, -np.inf, -1.0, "bad", True])
def test_invalid_economic_values_are_rejected_before_aggregation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    invalid,
) -> None:
    observed = [invalid, 1.0] if source == "tile" else [1.0]
    target = [invalid, 1.0] if source == "zcta" else [1.0]
    scaling_path = _scaling_fixture(tmp_path, monkeypatch, "EST_G", observed, target)

    with pytest.raises(ValueError, match="EST_G requires finite nonnegative"):
        econ.load_substation_economics(tmp_path, scaling_path)


def _allocation_fixture(tmp_path: Path):
    frame = gpd.GeoDataFrame({
        "SS_ID": ["b", "a"], "POP20": [40.0, 60.0], "schema_version": ["1.0.0"] * 2,
        "allocation_method": ["area"] * 2, "source_population_total_people": [100.0] * 2,
        "scientific_status": ["modeled_population_allocation"] * 2,
    }, geometry=[Point(0, 0), Point(1, 1)], crs=4326)
    network = tmp_path / "network.parquet"
    frame[["SS_ID", "geometry"]].to_parquet(network)
    source = tmp_path / "source.pkl"
    source.write_bytes(b"declared source fixture")
    path = tmp_path / "substation_population.parquet"
    frame.to_parquet(path)

    def write_manifest():
        data = {
            "producer": "allocate_population", "parameters": {"method": "area"},
            "outputs": [{"kind": "file", "sha256": econ._file_sha256(path)}],
            "dependencies": [{"kind": "file", "sha256": econ._file_sha256(item)} for item in [network, source]],
        }
        (tmp_path / "allocate_population.manifest.json").write_text(json.dumps(data), encoding="utf-8")

    write_manifest()
    return frame, path, network, source, write_manifest


def test_population_artifact_checks_network_source_identity_and_total(tmp_path: Path) -> None:
    _, path, network, source, _ = _allocation_fixture(tmp_path)

    frame = econ.load_population_allocation(path, network_path=network, source_path=source)

    assert frame.set_index("sub_id").POP20.to_dict() == {"a": 60.0, "b": 40.0}
    assert frame.POP20.sum() == 100.0


@pytest.mark.parametrize("changed", ["population", "network", "source"])
def test_population_artifact_rejects_changed_inputs_or_output(tmp_path: Path, changed: str) -> None:
    frame, path, network, source, _ = _allocation_fixture(tmp_path)
    if changed == "source":
        source.write_bytes(b"different source")
    elif changed == "network":
        frame.assign(SS_ID=["c", "d"])[["SS_ID", "geometry"]].to_parquet(network)
    else:
        frame.assign(POP20=[30.0, 70.0]).to_parquet(path)

    with pytest.raises(ValueError, match="checksum|does not match input"):
        econ.load_population_allocation(path, network_path=network, source_path=source)


@pytest.mark.parametrize("changed,error", [
    ({"SS_ID": ["a", "a"]}, "exact network asset set"),
    ({"SS_ID": ["a", "c"]}, "exact network asset set"),
    ({"POP20": [np.nan, 100.0]}, "finite nonnegative"),
    ({"POP20": [-1.0, 101.0]}, "finite nonnegative"),
    ({"POP20": [np.inf, 100.0]}, "finite nonnegative"),
    ({"source_population_total_people": [200.0, 200.0]}, "conserve its source total"),
    ({"schema_version": ["9.0.0"] * 2}, "unsupported population allocation schema"),
    ({"allocation_method": ["area", "developed_mask"]}, "invalid population allocation method"),
])
def test_population_artifact_rejects_incomplete_or_inconsistent_data(tmp_path: Path, changed, error: str) -> None:
    frame, path, network, source, write_manifest = _allocation_fixture(tmp_path)
    frame.assign(**changed).to_parquet(path)
    write_manifest()

    with pytest.raises(ValueError, match=error):
        econ.load_population_allocation(path, network_path=network, source_path=source)


@pytest.mark.parametrize("total", [np.nan, np.inf, -1.0])
def test_nonfinite_or_negative_population_totals_are_rejected(total: float) -> None:
    sectors, leontief, consumption = _model_inputs()
    with pytest.raises(ValueError, match="population total must be positive"):
        econ._run_hazard_io("flood", "scenario", pd.DataFrame(columns=["SS_ID"]),
                            pd.DataFrame(columns=["sub_id"]), sectors, leontief, consumption, total)


@pytest.mark.parametrize("probability", [np.nan, np.inf, -0.1, 1.1])
def test_invalid_geomagnetic_failure_weights_are_rejected(probability: float) -> None:
    affected = pd.DataFrame({"SS_ID": ["a"], "failure_mode": ["direct"], "mean_failure_prob": [probability]})
    with pytest.raises(ValueError, match="failure probabilities must be finite"):
        econ._run_hazard_io("geomag", "scenario", affected, pd.DataFrame({"sub_id": ["a"], "POP20": [100.0]}),
                            ["sector"], np.eye(1), np.array([100.0]), 100.0)


def test_partial_population_keeps_complete_losses_null_and_exposes_covered_sums() -> None:
    affected = pd.DataFrame({"SS_ID": ["a", "b"], "failure_mode": ["direct", "indirect"]})
    sub_econ = pd.DataFrame({"sub_id": ["a", "b", "c"], "POP20": [100.0, np.nan, 100.0]})

    result = econ._run_hazard_io("fzg", "scenario", affected, sub_econ, ["sector"],
                                 np.eye(1), np.array([econ.DAYS_PER_YEAR]), 200.0,
                                 missing_population_policy="propagate_null")

    assert pd.isna(result["pop_affected"])
    assert pd.isna(result["total_loss"])
    assert pd.isna(result["direct_loss"])
    assert pd.isna(result["multiplier"])
    assert result["delta_f"].isna().all()
    assert result["delta_x"].isna().all()
    assert result["covered_population"] == 100
    assert result["covered_total_loss"] == pytest.approx(0.5)
    assert result["n_missing_population"] == 1
    assert result["population_asset_coverage_fraction"] == 0.5


def test_partial_population_artifact_requires_explicit_unknown_geography(tmp_path: Path) -> None:
    frame, path, network, source, write_manifest = _allocation_fixture(tmp_path)
    frame["POP20"] = [np.nan, 100.0]
    frame["source_geometry_supported"] = [False, True]
    frame.to_parquet(path)
    write_manifest()

    with pytest.raises(ValueError, match="POP20 requires finite"):
        econ.load_population_allocation(path, network_path=network, source_path=source)
    result = econ.load_population_allocation(path, network_path=network, source_path=source, allow_incomplete=True)
    assert result.POP20.isna().sum() == 1
    frame["source_geometry_supported"] = True
    frame.to_parquet(path)
    write_manifest()
    with pytest.raises(ValueError, match="explicit absent source geography"):
        econ.load_population_allocation(path, network_path=network, source_path=source, allow_incomplete=True)
