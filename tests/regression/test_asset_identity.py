# Role: verify asset joins use stable identity
# Author: Dennies Bor
# Description: reorders synthetic asset frames and checks that joins use keys,
#              preserve geometry, and reject ambiguous identities.

from __future__ import annotations

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point

from scripts.fragility import _merge_columns_by_key


@pytest.mark.parametrize(
    ("key", "key_label", "left_ids", "right_ids"),
    [
        ("name", "line names", ["line-a", "line-b"], ["line-b", "line-a"]),
        (
            "SS_ID",
            "substation IDs",
            ["substation-a", "substation-b"],
            ["substation-b", "substation-a"],
        ),
    ],
)
def test_asset_columns_follow_key_when_rows_are_reordered(
    key: str,
    key_label: str,
    left_ids: list[str],
    right_ids: list[str],
) -> None:
    assets = pd.DataFrame(
        {
            key: left_ids,
            "intensity": [1.0, 2.0],
        }
    )
    costs = pd.DataFrame(
        {
            key: right_ids,
            "replacement_cost_usd": [20.0, 10.0],
        }
    )

    merged = _merge_columns_by_key(
        assets,
        costs,
        ["replacement_cost_usd"],
        key=key,
        key_label=key_label,
        left_label="hazard assets",
        right_label="asset costs",
    )

    assert merged[key].tolist() == left_ids
    assert merged["replacement_cost_usd"].tolist() == [10.0, 20.0]


def test_asset_columns_preserve_geometry_and_crs() -> None:
    hazard_lines = gpd.GeoDataFrame(
        {"name": ["line-a"], "geometry": [Point(0.0, 0.0)]},
        crs="EPSG:4326",
    )
    costs = pd.DataFrame(
        {
            "name": ["line-a"],
            "replacement_cost_usd": [10.0],
        }
    )

    merged = _merge_columns_by_key(
        hazard_lines,
        costs,
        ["replacement_cost_usd"],
        key="name",
        key_label="line names",
        left_label="hazard lines",
        right_label="line costs",
    )

    assert isinstance(merged, gpd.GeoDataFrame)
    assert merged.crs == hazard_lines.crs
    assert merged.geometry.equals(hazard_lines.geometry)


def test_asset_columns_reject_duplicate_keys() -> None:
    hazard_lines = pd.DataFrame({"name": ["line-a"], "intensity": [1.0]})
    costs = pd.DataFrame(
        {
            "name": ["line-a", "line-a"],
            "replacement_cost_usd": [10.0, 20.0],
        }
    )

    with pytest.raises(ValueError, match="line costs has duplicate line names"):
        _merge_columns_by_key(
            hazard_lines,
            costs,
            ["replacement_cost_usd"],
            key="name",
            key_label="line names",
            left_label="hazard lines",
            right_label="line costs",
        )


def test_asset_columns_reject_missing_matches() -> None:
    substations = pd.DataFrame(
        {
            "SS_ID": ["substation-a", "substation-b"],
            "intensity": [1.0, 2.0],
        }
    )
    costs = pd.DataFrame(
        {
            "SS_ID": ["substation-a"],
            "replacement_cost_usd": [10.0],
        }
    )

    with pytest.raises(ValueError, match="asset costs is missing substation IDs"):
        _merge_columns_by_key(
            substations,
            costs,
            ["replacement_cost_usd"],
            key="SS_ID",
            key_label="substation IDs",
            left_label="hazard substations",
            right_label="asset costs",
        )


def test_asset_columns_allow_explicit_partial_results() -> None:
    substations = pd.DataFrame(
        {
            "SS_ID": ["substation-a", "substation-b"],
            "replacement_cost_usd": [10.0, 20.0],
        }
    )
    partial_results = pd.DataFrame(
        {
            "SS_ID": ["substation-a"],
            "edr_geomag": [0.25],
        }
    )

    merged = _merge_columns_by_key(
        substations,
        partial_results,
        ["edr_geomag"],
        key="SS_ID",
        key_label="substation IDs",
        left_label="substation cost table",
        right_label="geomagnetic substation results",
        require_all=False,
    )

    assert merged.loc[0, "edr_geomag"] == 0.25
    assert pd.isna(merged.loc[1, "edr_geomag"])


def test_asset_columns_reject_overlapping_outputs() -> None:
    hazard_lines = pd.DataFrame(
        {
            "name": ["line-a"],
            "replacement_cost_usd": [5.0],
        }
    )
    costs = pd.DataFrame(
        {
            "name": ["line-a"],
            "replacement_cost_usd": [10.0],
        }
    )

    with pytest.raises(ValueError, match="hazard lines already has columns"):
        _merge_columns_by_key(
            hazard_lines,
            costs,
            ["replacement_cost_usd"],
            key="name",
            key_label="line names",
            left_label="hazard lines",
            right_label="line costs",
        )
