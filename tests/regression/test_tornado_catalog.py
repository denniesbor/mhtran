# Role: characterize the tornado catalogue, event identity, and aggregation behavior
# Author: Dennies Bor
# Description: uses compact synthetic inputs to record filtering, buffering,
#              event identity, event versus node counting, missing support, and
#              denominator behavior. Empty results retain the schema and
#              missing values at assets. Tests named legacy characterize
#              existing assumptions and do not endorse them.

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString
from shapely.geometry import Point

import scripts.hazard_tornado as hazard_tornado

EVENT_COLUMNS = list(hazard_tornado.EVENT_METRIC_COLUMNS)
LINE_COLUMNS = EVENT_COLUMNS + list(hazard_tornado.LINE_NODE_METRIC_COLUMNS)


def test_catalog_filter_excludes_unknown_magnitude_before_counting() -> None:
    track = LineString([(0, 0), (100, 0)])
    raw = gpd.GeoDataFrame(
        {
            "mag": [0, -9, 2, 2, 2],
            "yr": [1996, 2000, 1995, 2001, 2002],
            "wid": [100] * 5,
        },
        index=["known", "unknown", "old", "missing", "empty"],
        geometry=[track, track, track, None, LineString()],
        crs=hazard_tornado.METRIC_CRS,
    )
    original = raw.copy(deep=True)

    result = hazard_tornado._clean_tracks(raw, start_year=1996)

    assert result.index.tolist() == ["known"]
    assert result["event_id"].tolist() == [0]
    pd.testing.assert_frame_equal(raw, original)


@pytest.mark.parametrize(
    ("width_yards", "radius_m"),
    [(100.0, 91.44), (10.0, 50.0), (0.0, 50.0), (np.nan, 50.0)],
)
def test_legacy_buffer_uses_full_width_as_radius_with_minimum(
    width_yards: float,
    radius_m: float,
) -> None:
    raw = gpd.GeoDataFrame(
        {"mag": [1], "yr": [2000], "wid": [width_yards]},
        geometry=[LineString([(0, 0), (100, 0)])],
        crs=hazard_tornado.METRIC_CRS,
    )

    result = hazard_tornado._clean_tracks(raw, start_year=1996)

    assert result.loc[0, "buf_m"] == pytest.approx(radius_m)
    assert result.geometry.iloc[0].bounds == pytest.approx(
        (-radius_m, -radius_m, 100 + radius_m, radius_m)
    )


def _spc_like_records() -> gpd.GeoDataFrame:
    path_a = LineString([(0, 0), (100, 0)])
    path_b = LineString([(0, 500), (100, 500)])
    return gpd.GeoDataFrame(
        {
            "yr": [2015, 2015, 2001, 2001, 2001],
            "om": [610626, 610626, 56, 56, 57],
            "time": ["18:32:00", "18:32:00", "03:30:00", "03:40:00", "03:40:00"],
            "st": ["IA", "IA", "FL", "FL", "FL"],
            "mag": [1, 1, 2, 2, 2],
            "wid": [50, 50, 350, 300, 300],
        },
        index=["dup_a", "dup_b", "shared_om_a", "shared_om_b", "same_path"],
        geometry=[path_a, path_a, path_a, path_b, path_b],
        crs=hazard_tornado.METRIC_CRS,
    )


def test_event_identity_collapses_only_exact_duplicate_source_records() -> None:
    raw = _spc_like_records()

    result = hazard_tornado._clean_tracks(raw, start_year=1996)

    assert result.index.tolist() == [
        "dup_a", "shared_om_a", "shared_om_b", "same_path",
    ]
    assert result["event_id"].tolist() == [0, 1, 2, 3]
    assert result.loc[["shared_om_a", "shared_om_b"], "om"].nunique() == 1


def test_event_identity_is_deterministic_and_ignores_missing_optional_fields() -> None:
    minimal = gpd.GeoDataFrame(
        {"mag": [2, 2], "yr": [2000, 2000], "wid": [100, 100]},
        geometry=[LineString([(0, 0), (100, 0)]), LineString([(0, 5), (100, 5)])],
        crs=hazard_tornado.METRIC_CRS,
    )

    first = hazard_tornado._clean_tracks(minimal, start_year=1996)
    second = hazard_tornado._clean_tracks(minimal, start_year=1996)

    assert first["event_id"].tolist() == [0, 1]
    pd.testing.assert_series_equal(first["event_id"], second["event_id"])


def test_unmatched_substations_differ_from_observed_zero_ef2plus_counts() -> None:
    joined = gpd.GeoDataFrame(
        {
            "event_id": [10.0, np.nan, 11.0, 12.0],
            "mag": [1.0, np.nan, 2.0, 3.0],
            "yr": [2000, np.nan, 2000, 2001],
        },
        index=pd.Index(["weak", "unmatched", "strong", "strong"], name="SS_ID"),
        geometry=[Point(0, 0)] * 4,
        crs=hazard_tornado.METRIC_CRS,
    )
    asset_ids = pd.Index(["strong", "unmatched", "weak"], name="SS_ID")

    result = hazard_tornado._hit_agg(joined, n_years=29, by_line=False)
    assets = pd.DataFrame(index=asset_ids).join(result)

    assert result.columns.tolist() == EVENT_COLUMNS
    assert assets.index.equals(asset_ids)
    assert assets.loc["unmatched"].isna().all()
    assert assets.loc["weak", "total_hits"] == 1
    assert assets.loc["weak", "annual_hit_rate"] == pytest.approx(1 / 29)
    assert assets.loc["weak", "annual_ef2plus_rate"] == 0
    assert assets.loc["strong", "total_hits"] == 2
    assert assets.loc["strong", "annual_ef2plus_rate"] == pytest.approx(2 / 29)


def test_line_counts_one_event_once_and_reports_nodes_separately() -> None:
    joined = gpd.GeoDataFrame(
        {
            "line_id": [17, 17, 17, 17],
            "event_id": [41, 41, 41, 42],
            "mag": [2, 2, 2, 1],
            "yr": [2000, 2000, 2000, 2003],
        },
        index=[100, 101, 102, 101],
        geometry=[Point(0, 0), Point(10, 0), Point(20, 0), Point(10, 0)],
        crs=hazard_tornado.METRIC_CRS,
    )

    result = hazard_tornado._hit_agg(joined, n_years=29, by_line=True)

    assert result.columns.tolist() == LINE_COLUMNS
    assert result.loc[17, "total_hits"] == 2
    assert result.loc[17, "ef2plus_hits"] == 1
    assert result.loc[17, "annual_hit_rate"] == pytest.approx(2 / 29)
    assert result.loc[17, "annual_ef2plus_rate"] == pytest.approx(1 / 29)
    assert result.loc[17, "max_mag"] == 2
    assert result.loc[17, "n_unique_years"] == 2
    assert result.loc[17, "node_intersections"] == 4
    assert result.loc[17, "affected_node_count"] == 3


def test_duplicating_sampling_nodes_cannot_multiply_the_same_event() -> None:
    base = gpd.GeoDataFrame(
        {
            "line_id": [17, 17],
            "event_id": [41, 42],
            "mag": [3, 0],
            "yr": [2000, 2001],
        },
        index=[100, 101],
        geometry=[Point(0, 0), Point(10, 0)],
        crs=hazard_tornado.METRIC_CRS,
    )
    resampled = pd.concat(
        [base, base.set_index(base.index + 500), base.set_index(base.index + 900)]
    )

    sparse = hazard_tornado._hit_agg(base, n_years=29, by_line=True)
    dense = hazard_tornado._hit_agg(resampled, n_years=29, by_line=True)

    pd.testing.assert_frame_equal(sparse[EVENT_COLUMNS], dense[EVENT_COLUMNS])
    assert sparse.loc[17, "node_intersections"] == 2
    assert dense.loc[17, "node_intersections"] == 6
    assert dense.loc[17, "affected_node_count"] == 6
    assert dense.loc[17, "total_hits"] == 2


def test_aggregation_rejects_joins_without_event_identity() -> None:
    joined = gpd.GeoDataFrame(
        {"line_id": [17], "mag": [2], "yr": [2000]},
        geometry=[Point(0, 0)],
        crs=hazard_tornado.METRIC_CRS,
    )

    with pytest.raises(ValueError, match="event_id"):
        hazard_tornado._hit_agg(joined, n_years=29, by_line=True)


@pytest.mark.parametrize("magnitudes", [[], [np.nan]])
@pytest.mark.parametrize("by_line", [False, True])
def test_all_unmatched_aggregation_retains_metric_columns(
    magnitudes: list[float],
    by_line: bool,
) -> None:
    joined = gpd.GeoDataFrame(
        {
            "event_id": [np.nan] * len(magnitudes),
            "mag": magnitudes,
            "yr": [np.nan] * len(magnitudes),
            "line_id": [17] * len(magnitudes),
        },
        geometry=[Point(0, 0)] * len(magnitudes),
        crs=hazard_tornado.METRIC_CRS,
    )

    result = hazard_tornado._hit_agg(joined, n_years=29, by_line=by_line)

    assert result.empty
    assert result.columns.tolist() == (LINE_COLUMNS if by_line else EVENT_COLUMNS)


def _isolate_producer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    intersect: bool,
    node_copies: int = 1,
) -> Mock:
    tracks = gpd.GeoDataFrame(
        {"mag": [2, 1], "yr": [2000, 2001], "wid": [100, 100]},
        geometry=[
            LineString([(0, 0), (100, 0)]),
            LineString([(0, 10000), (100, 10000)]),
        ],
        crs=hazard_tornado.METRIC_CRS,
    )
    location = Point(50, 0) if intersect else Point(50, 20000)
    subs = gpd.GeoDataFrame(
        {"SS_ID": ["far", "candidate"]},
        index=[91, 37],
        geometry=[Point(50, 30000), location],
        crs=hazard_tornado.METRIC_CRS,
    )
    node_points = [Point(location.x + offset, location.y) for offset in range(node_copies)]
    nodes = gpd.GeoDataFrame(
        {"line_id": [17] * node_copies},
        geometry=node_points,
        crs=hazard_tornado.METRIC_CRS,
    )
    lines = gpd.GeoDataFrame(
        {"name": ["line-a"]},
        index=[17],
        geometry=[LineString([(0, 0), (100, 0)])],
        crs=hazard_tornado.METRIC_CRS,
    )
    manifest = Mock()
    monkeypatch.setattr(hazard_tornado, "_artifacts", lambda start_year, outputs, **options: manifest)
    monkeypatch.setattr(hazard_tornado, "HOTSPOTS_DIR", tmp_path / "archive")
    monkeypatch.setattr(hazard_tornado, "SUBS_OUT", tmp_path / "archive" / "subs.parquet")
    monkeypatch.setattr(hazard_tornado, "LINES_OUT", tmp_path / "archive" / "lines.parquet")
    monkeypatch.setattr(hazard_tornado, "load_tornado_tracks", lambda: tracks)
    monkeypatch.setattr(hazard_tornado, "load_subs", lambda: subs)
    monkeypatch.setattr(hazard_tornado, "load_nodes", lambda: nodes)
    monkeypatch.setattr(hazard_tornado, "load_lines", lambda: lines)
    return manifest


def test_producer_divides_by_declared_complete_span(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    manifest = _isolate_producer(monkeypatch, tmp_path, intersect=True)

    assert hazard_tornado.main(start_year=2000, end_year=2001, force=True) == 0

    subs = gpd.read_parquet(tmp_path / "archive" / "subs.parquet").set_index("SS_ID")
    lines = gpd.read_parquet(tmp_path / "archive" / "lines.parquet").set_index("name")
    assert subs.loc["candidate", "annual_hit_rate"] == 0.5
    assert pd.isna(subs.loc["far", "annual_hit_rate"])
    assert lines.loc["line-a", "annual_hit_rate"] == 0.5
    assert lines.loc["line-a", "node_intersections"] == 1
    assert lines.loc["line-a", "affected_node_count"] == 1
    manifest.write_manifest.assert_called_once_with()


def test_producer_line_rate_is_invariant_to_node_sampling_density(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _isolate_producer(monkeypatch, tmp_path, intersect=True, node_copies=12)

    assert hazard_tornado.main(start_year=2000, end_year=2001, force=True) == 0

    lines = gpd.read_parquet(tmp_path / "archive" / "lines.parquet").set_index("name")
    assert lines.loc["line-a", "total_hits"] == 1
    assert lines.loc["line-a", "annual_hit_rate"] == 0.5
    assert lines.loc["line-a", "node_intersections"] == 12
    assert lines.loc["line-a", "affected_node_count"] == 12


def test_producer_writes_null_metrics_when_no_assets_intersect_tracks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    manifest = _isolate_producer(monkeypatch, tmp_path, intersect=False)

    assert hazard_tornado.main(start_year=2000, end_year=2001, force=True) == 0

    for filename, columns in (("subs.parquet", EVENT_COLUMNS), ("lines.parquet", LINE_COLUMNS)):
        result = gpd.read_parquet(tmp_path / "archive" / filename)
        assert len(result) == (2 if filename == "subs.parquet" else 1)
        assert result[columns].isna().all().all()
    manifest.write_manifest.assert_called_once_with()


def test_producer_output_dir_leaves_archive_paths_untouched(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured: dict[str, tuple[Path, Path]] = {}
    manifest = _isolate_producer(monkeypatch, tmp_path, intersect=True)

    def _capture(start_year: int, outputs: tuple[Path, Path], **options: object) -> Mock:
        captured["outputs"] = outputs
        return manifest

    monkeypatch.setattr(hazard_tornado, "_artifacts", _capture)
    candidate = tmp_path / "candidate"

    assert hazard_tornado.main(
        start_year=2000, end_year=2001, force=True, output_dir=candidate
    ) == 0

    assert captured["outputs"] == (candidate / "subs.parquet", candidate / "lines.parquet")
    assert (candidate / "subs.parquet").is_file()
    assert (candidate / "lines.parquet").is_file()
    assert not (tmp_path / "archive").exists()
    manifest.write_manifest.assert_called_once_with()


def _single_track(width_yards: float, *, degenerate: bool = False) -> gpd.GeoDataFrame:
    geometry = LineString([(0, 0), (0, 0)]) if degenerate else LineString([(0, 0), (100, 0)])
    return gpd.GeoDataFrame(
        {"mag": [1], "yr": [2000], "wid": [width_yards]},
        geometry=[geometry],
        crs=hazard_tornado.METRIC_CRS,
    )


@pytest.mark.parametrize(
    ("width_yards", "min_radius_m", "radius_m"),
    [(200.0, 50.0, 91.44), (100.0, 50.0, 50.0), (100.0, 25.0, 45.72), (np.nan, 25.0, 25.0)],
)
def test_half_width_rule_makes_corridor_equal_reported_width(
    width_yards: float,
    min_radius_m: float,
    radius_m: float,
) -> None:
    result = hazard_tornado._clean_tracks(
        _single_track(width_yards),
        start_year=1996,
        buffer_rule="half_width_radius",
        min_radius_m=min_radius_m,
    )

    assert result.loc[0, "buf_m"] == pytest.approx(radius_m)
    assert result.geometry.iloc[0].bounds == pytest.approx(
        (-radius_m, -radius_m, 100 + radius_m, radius_m)
    )


def test_default_options_reproduce_legacy_buffer() -> None:
    legacy = hazard_tornado._clean_tracks(_single_track(100.0), start_year=1996)
    explicit = hazard_tornado._clean_tracks(
        _single_track(100.0),
        start_year=1996,
        buffer_rule="full_width_radius",
        min_radius_m=50.0,
        degenerate_path_rule="disc",
    )

    assert legacy.loc[0, "buf_m"] == pytest.approx(91.44)
    assert legacy.geometry.iloc[0].equals(explicit.geometry.iloc[0])


def test_degenerate_path_disc_rule_keeps_point_with_minimum_radius() -> None:
    result = hazard_tornado._clean_tracks(_single_track(10.0, degenerate=True), start_year=1996)

    assert result.loc[0, "degenerate_path"]
    assert result.loc[0, "buf_m"] == pytest.approx(50.0)
    assert result.geometry.iloc[0].bounds == pytest.approx((-50, -50, 50, 50))


def test_degenerate_path_exclude_rule_drops_only_zero_length_paths() -> None:
    raw = pd.concat(
        [_single_track(100.0), _single_track(100.0, degenerate=True)],
        ignore_index=True,
    )

    result = hazard_tornado._clean_tracks(
        raw, start_year=1996, degenerate_path_rule="exclude"
    )

    assert result.index.tolist() == [0]
    assert not result["degenerate_path"].any()
    with pytest.raises(ValueError, match="degenerate"):
        hazard_tornado._clean_tracks(
            _single_track(100.0, degenerate=True),
            start_year=1996,
            degenerate_path_rule="exclude",
        )


@pytest.mark.parametrize(
    "options",
    [
        {"buffer_rule": "footprint"},
        {"degenerate_path_rule": "drop"},
        {"min_radius_m": -1.0},
        {"min_radius_m": np.nan},
    ],
)
def test_unknown_buffer_options_are_rejected(options: dict) -> None:
    with pytest.raises(ValueError):
        hazard_tornado._clean_tracks(_single_track(100.0), start_year=1996, **options)


def test_producer_records_buffer_options_in_manifest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _isolate_producer(monkeypatch, tmp_path, intersect=True)
    captured: dict[str, object] = {}

    def _capture(start_year: int, outputs: tuple[Path, Path], **options: object) -> Mock:
        captured.update(options)
        return Mock()

    monkeypatch.setattr(hazard_tornado, "_artifacts", _capture)

    assert hazard_tornado.main(
        start_year=2000,
        end_year=2001,
        force=True,
        output_dir=tmp_path / "candidate",
        buffer_rule="half_width_radius",
        min_radius_m=25.0,
        degenerate_path_rule="exclude",
    ) == 0

    assert captured == {
        "end_year": 2001,
        "buffer_rule": "half_width_radius",
        "min_radius_m": 25.0,
        "degenerate_path_rule": "exclude",
    }


def test_default_manifest_parameters_name_the_archived_rules(tmp_path: Path) -> None:
    artifacts = hazard_tornado._artifacts(
        1996, (tmp_path / "subs.parquet", tmp_path / "lines.parquet")
    )

    assert artifacts.parameters["start_year"] == 1996
    assert artifacts.parameters["end_year"] == 2024
    assert artifacts.parameters["complete_catalog_years"] == 29
    assert artifacts.parameters["buffer_rule"] == "full_width_radius"
    assert artifacts.parameters["min_radius_m"] == 50.0
    assert artifacts.parameters["degenerate_path_rule"] == "disc"
    assert artifacts.parameters["event_identity_rule"] == hazard_tornado.EVENT_IDENTITY_RULE


def test_producer_rejects_declared_span_with_missing_year(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _isolate_producer(monkeypatch, tmp_path, intersect=True)

    with pytest.raises(ValueError, match="missing years.*2002"):
        hazard_tornado.main(start_year=2000, end_year=2002, force=True)
    assert not (tmp_path / "archive").exists()


def test_catalog_years_requires_every_declared_year() -> None:
    torn = gpd.GeoDataFrame(
        {"yr": [1996, 1997, 1999]},
        geometry=[Point(0, 0)] * 3,
        crs=hazard_tornado.METRIC_CRS,
    )

    with pytest.raises(ValueError, match=r"\[1998\]"):
        hazard_tornado._catalog_years(torn, start_year=1996, end_year=1999)
    with pytest.raises(ValueError, match="precedes"):
        hazard_tornado._catalog_years(torn, start_year=1999, end_year=1996)
    assert hazard_tornado._catalog_years(torn, start_year=1996, end_year=1997) == 2


def test_clean_tracks_excludes_years_after_declared_end() -> None:
    raw = gpd.GeoDataFrame(
        {"mag": [1, 1], "yr": [2024, 2025], "wid": [100, 100]},
        geometry=[LineString([(0, 0), (100, 0)])] * 2,
        crs=hazard_tornado.METRIC_CRS,
    )

    result = hazard_tornado._clean_tracks(raw, start_year=1996, end_year=2024)

    assert result["yr"].tolist() == [2024]


def test_source_with_spc_segment_fields_is_rejected() -> None:
    raw = _spc_like_records().assign(ns=1, sn=1, sg=1)

    with pytest.raises(ValueError, match="segment fields"):
        hazard_tornado._clean_tracks(raw, start_year=1996)


def test_novel_shared_event_number_is_rejected_however_rare() -> None:
    # One unadjudicated shared pair among many records must fail. Rarity is not
    # an identity rule, because a new vintage could introduce a few segment rows.
    count = 400
    raw = gpd.GeoDataFrame(
        {
            "yr": [2000] * count,
            "om": [7, 7] + list(range(100, count + 98)),
            "mag": [1] * count,
            "wid": [100] * count,
        },
        geometry=[LineString([(0, index), (100, index)]) for index in range(count)],
        crs=hazard_tornado.METRIC_CRS,
    )

    with pytest.raises(ValueError, match="have not been adjudicated"):
        hazard_tornado._clean_tracks(raw, start_year=1996)


def test_adjudicated_shared_event_numbers_are_kept_as_distinct_tornadoes() -> None:
    # (2001, 56) is two separate Florida tornadoes that reuse one event number.
    raw = gpd.GeoDataFrame(
        {
            "yr": [2001, 2001, 2001],
            "om": [56, 56, 57],
            "stn": [9, 10, 11],
            "mag": [2, 2, 1],
            "wid": [100, 100, 100],
        },
        geometry=[
            LineString([(0, 0), (100, 0)]),
            LineString([(0, 500), (100, 500)]),
            LineString([(0, 900), (100, 900)]),
        ],
        crs=hazard_tornado.METRIC_CRS,
    )

    result = hazard_tornado._clean_tracks(raw, start_year=1996)

    assert len(result) == 3
    assert result["event_id"].nunique() == 3


def test_identity_key_uses_every_source_attribute() -> None:
    # Two rows identical except for injuries are distinct source records.
    raw = gpd.GeoDataFrame(
        {
            "yr": [2001, 2001],
            "om": [56, 56],
            "mag": [2, 2],
            "wid": [100, 100],
            "inj": [0, 3],
        },
        geometry=[LineString([(0, 0), (100, 0)])] * 2,
        crs=hazard_tornado.METRIC_CRS,
    )

    result = hazard_tornado._clean_tracks(raw, start_year=1996)

    assert len(result) == 2
    assert result["event_id"].tolist() == [0, 1]


def test_missing_width_is_recorded_and_not_an_observed_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = gpd.GeoDataFrame(
        {"mag": [1, 1], "yr": [2000, 2000], "wid": [np.nan, 0.0], "om": [1, 2]},
        geometry=[LineString([(0, 0), (100, 0)]), LineString([(0, 50), (100, 50)])],
        crs=hazard_tornado.METRIC_CRS,
    )

    warnings: list[str] = []
    monkeypatch.setattr(
        hazard_tornado.log, "warning", lambda message, *args: warnings.append(message % args)
    )
    result = hazard_tornado._clean_tracks(raw, start_year=1996)

    assert result.attrs["missing_width_records"] == 1
    assert any("no reported width" in message for message in warnings)
    # Both land on the declared floor, but the unknown one is counted and logged.
    assert result["buf_m"].tolist() == [50.0, 50.0]


def test_artifacts_carry_the_rate_basis_with_the_data(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _isolate_producer(monkeypatch, tmp_path, intersect=True)

    assert hazard_tornado.main(start_year=2000, end_year=2001, force=True) == 0

    subs = gpd.read_parquet(tmp_path / "archive" / "subs.parquet")
    lines = gpd.read_parquet(tmp_path / "archive" / "lines.parquet")
    assert set(lines["rate_basis"]) == {hazard_tornado.LINE_RATE_BASIS}
    assert set(subs["rate_basis"]) == {hazard_tornado.SUB_RATE_BASIS}
    assert "distinct_tornado_events" in hazard_tornado.LINE_RATE_BASIS


def test_duplicate_node_identity_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _isolate_producer(monkeypatch, tmp_path, intersect=True)
    duplicated = gpd.GeoDataFrame(
        {"line_id": [17, 17]},
        index=[5, 5],
        geometry=[Point(50, 0), Point(51, 0)],
        crs=hazard_tornado.METRIC_CRS,
    )
    monkeypatch.setattr(hazard_tornado, "load_nodes", lambda: duplicated)

    with pytest.raises(ValueError, match="duplicate index"):
        hazard_tornado.main(start_year=2000, end_year=2001, force=True)
