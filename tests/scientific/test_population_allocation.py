# Role: verify population conservation and spatial allocation boundaries
# Author: Dennies Bor
# Description: uses small polygons and rasters to test source conservation,
#              stable asset identity, mask support, nodata, and coincident sites.

from __future__ import annotations

import pickle
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Point
from shapely.geometry import box

import preprocess.allocate_population as population
from utils import ArtifactSet


def _inputs() -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    subs = gpd.GeoDataFrame(
        {"SS_ID": ["a", "b", "c"]}, geometry=[Point(1, 1), Point(3, 1), Point(6, 1)], crs=5070,
    )
    source = gpd.GeoDataFrame(
        {"ZCTA": ["00001", "00002"], "POP20": [120.0, 80.0]},
        geometry=[box(0, 0, 4, 2), box(4, 0, 8, 2)], crs=5070,
    )
    return subs, source


def _allocate(subs, source, **kwargs):
    return population.allocate_population(
        subs, source, coincident_policy="equal_share", unsupported_policy="area", **kwargs,
    )


def _mask(tmp_path: Path, values: np.ndarray) -> Path:
    path = tmp_path / "mask.tif"
    with rasterio.open(path, "w", driver="GTiff", height=2, width=8, count=1,
                       dtype="uint8", crs=5070, transform=from_origin(0, 2, 1, 1), nodata=255) as stream:
        stream.write(values.astype(np.uint8), 1)
    return path


def test_area_allocation_conserves_each_source_and_matches_geographic_ownership() -> None:
    subs, source = _inputs()
    allocated, cells, balance, weights = _allocate(subs, source, method="area")

    assert allocated.set_index("SS_ID")["POP20"].to_dict() == pytest.approx({"a": 60, "b": 70, "c": 70})
    assert allocated.POP20.sum() == pytest.approx(200.0)
    np.testing.assert_allclose(balance.POP20, balance.allocated_population_people)
    np.testing.assert_allclose(weights.groupby("ZCTA").weight.sum(), 1.0)
    for _, row in subs.iterrows():
        assert cells.set_index("site_id").loc[row.SS_ID, "geometry"].covers(row.geometry)


def test_allocation_is_invariant_to_source_and_asset_order() -> None:
    subs, source = _inputs()
    left = _allocate(subs, source, method="area")[0].set_index("SS_ID").sort_index()
    right = _allocate(subs.iloc[::-1], source.iloc[::-1], method="area")[0].set_index("SS_ID").sort_index()
    pd.testing.assert_frame_equal(left, right)


def test_coincident_assets_require_an_explicit_rule_and_share_without_extra_population() -> None:
    subs, source = _inputs()
    duplicate = subs.iloc[[0]].assign(SS_ID="aa")
    subs = gpd.GeoDataFrame(pd.concat([subs, duplicate], ignore_index=True), crs=subs.crs)
    with pytest.raises(ValueError, match="explicit sharing rule"):
        population.build_service_areas(subs, source, coincident_policy="error")
    allocated, cells, _, _ = _allocate(subs, source, method="area")

    assert len(cells) == 3
    assert allocated.set_index("SS_ID").POP20.to_dict() == pytest.approx({"a": 30, "aa": 30, "b": 70, "c": 70})
    assert allocated.POP20.sum() == pytest.approx(200.0)


@pytest.mark.parametrize("invalid", [None, np.nan, np.inf, -1.0, "bad", True])
def test_unknown_or_invalid_source_population_is_rejected(invalid) -> None:
    subs, source = _inputs()
    source["POP20"] = pd.Series([invalid, 80], dtype=object)
    with pytest.raises(ValueError, match="POP20 requires finite nonnegative"):
        _allocate(subs, source, method="area")


def test_duplicate_asset_and_source_identifiers_are_rejected() -> None:
    subs, source = _inputs()
    with pytest.raises(ValueError, match="unique nonempty SS_ID"):
        _allocate(subs.assign(SS_ID=["a", "a", "c"]), source, method="area")
    with pytest.raises(ValueError, match="duplicate ZCTA"):
        _allocate(subs, source.assign(ZCTA=["00001", "00001"]), method="area")


def test_mask_allocation_uses_only_eligible_pixels_and_excludes_nodata(tmp_path: Path) -> None:
    subs, source = _inputs()
    values = np.zeros((2, 8), dtype=np.uint8)
    values[0, [0, 5, 6]] = 1
    values[1, 3] = 255
    path = _mask(tmp_path, values)
    allocated, _, balance, _ = _allocate(subs, source, method="developed_mask", mask_path=path)

    assert allocated.set_index("SS_ID").POP20.to_dict() == pytest.approx({"a": 120, "b": 0, "c": 80})
    assert balance.eligible_pixel_count.tolist() == [1, 2]
    assert set(balance.allocation_basis) == {"developed_mask"}


def test_mask_counts_are_global_across_processing_blocks(tmp_path: Path) -> None:
    subs, source = _inputs()
    path = _mask(tmp_path, np.ones((2, 8), dtype=np.uint8))
    first = _allocate(subs, source, method="developed_mask", mask_path=path, block_size=1)
    second = _allocate(subs.iloc[::-1], source.iloc[::-1], method="developed_mask", mask_path=path, block_size=3)

    pd.testing.assert_frame_equal(first[0].reset_index(drop=True), second[0].reset_index(drop=True))
    assert first[0].POP20.sum() == pytest.approx(200)
    np.testing.assert_allclose(first[2].POP20, first[2].allocated_population_people)
    assert first[0].set_index("SS_ID").POP20.to_dict() == pytest.approx({"a": 60, "b": 80, "c": 60})


def test_unsupported_mask_zones_are_reported_and_fallback_is_explicit(tmp_path: Path) -> None:
    subs, source = _inputs()
    values = np.zeros((2, 8), dtype=np.uint8)
    values[0, 5] = 1
    path = _mask(tmp_path, values)
    with pytest.raises(ValueError, match="populated ZCTAs have no eligible pixels"):
        population.allocate_population(subs, source, method="developed_mask", coincident_policy="equal_share",
                                       unsupported_policy="error", mask_path=path)
    allocated, _, balance, _ = _allocate(subs, source, method="developed_mask", mask_path=path)

    assert allocated.set_index("SS_ID").POP20.to_dict() == pytest.approx({"a": 60, "b": 60, "c": 80})
    assert balance.set_index("ZCTA").loc["00001", "allocation_basis"] == "area_without_mask_support"
    assert allocated.POP20.sum() == pytest.approx(200)


def test_unexpected_mask_classes_are_rejected(tmp_path: Path) -> None:
    subs, source = _inputs()
    path = _mask(tmp_path, np.full((2, 8), 21, dtype=np.uint8))
    with pytest.raises(ValueError, match="expected binary values"):
        _allocate(subs, source, method="developed_mask", mask_path=path)


def test_absent_source_geography_remains_unknown_under_explicit_partial_policy() -> None:
    subs, source = _inputs()
    source = source.iloc[[0]].copy()
    with pytest.raises(ValueError, match="population remains unknown"):
        _allocate(subs, source, method="area")
    allocated, _, _, _ = _allocate(subs, source, method="area", outside_source_policy="retain_null")

    assert pd.isna(allocated.set_index("SS_ID").loc["c", "POP20"])
    assert not allocated.set_index("SS_ID").loc["c", "source_geometry_supported"]
    assert allocated.POP20.sum(min_count=1) == pytest.approx(120)


def test_native_census_population_replaces_an_incomplete_import_join(tmp_path: Path) -> None:
    _, source = _inputs()
    source_path = tmp_path / "source.pkl"
    with source_path.open("wb") as stream:
        pickle.dump((None, None, None, source), stream)
    census = tmp_path / "census.json"
    census.write_text(json.dumps({"features": [
        {"attributes": {"GEOID": "00001", "POP100": 150}},
        {"attributes": {"GEOID": "00002", "POP100": 80}},
    ]}), encoding="utf-8")

    actual = population.load_population_source(source_path, census)

    assert actual.POP20.tolist() == [150, 80]
    assert actual.attrs["imported_population_total_people"] == 200
    assert actual.attrs["changed_population_zctas"] == 1


def test_incomplete_native_census_population_is_rejected(tmp_path: Path) -> None:
    _, source = _inputs()
    source_path = tmp_path / "source.pkl"
    with source_path.open("wb") as stream:
        pickle.dump((None, None, None, source), stream)
    census = tmp_path / "census.json"
    census.write_text(json.dumps({"features": [
        {"attributes": {"GEOID": "00001", "POP100": 150}},
    ]}), encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete or invalid population"):
        population.load_population_source(source_path, census)


def test_population_producer_records_outputs_and_cache_dependencies(tmp_path: Path, monkeypatch) -> None:
    subs, source = _inputs()
    network_path = tmp_path / "network.parquet"
    subs.to_parquet(network_path)
    source_path = tmp_path / "source.pkl"
    with source_path.open("wb") as stream:
        pickle.dump((None, None, None, source), stream)
    output_dir = tmp_path / "candidate"
    monkeypatch.setattr(population.ArtifactSet, "for_module", lambda module, **kwargs: ArtifactSet(
        producer="allocate_population", outputs=kwargs["outputs"], dependencies=kwargs["dependencies"],
        parameters=kwargs["parameters"], root=tmp_path,
    ))
    arguments = dict(output_dir=output_dir, method="area", coincident_policy="equal_share",
                     unsupported_policy="error", network_path=network_path, source_path=source_path)
    assert population.main(**arguments) == 0
    assert (output_dir / "allocate_population.manifest.json").is_file()
    assert pd.read_parquet(output_dir / "substation_population.parquet").POP20.sum() == pytest.approx(200)
    monkeypatch.setattr(population, "load_population_source", lambda path: pytest.fail("current candidate loaded source"))
    assert population.main(**arguments) == 0
