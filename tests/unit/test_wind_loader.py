# Role: verify the county wind exceedance input boundary
# Author: Dennies Bor
# Description: checks identifiers, units, missing values, and ordering without
#              assigning a temporal basis or replacing unsupported estimates.

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import utils.load_data as load_data


@pytest.fixture
def wind_table() -> pd.DataFrame:
    return pd.DataFrame({
        "fips": ["51001", "1001.0", "01003", "01005"],
        "latitude": [37.0, 32.0, 30.0, 31.0],
        "longitude": [-75.0, -86.0, -87.0, -85.0],
        "pe_1pct_maxwind": [80.0, 70.0, 0.0, "NA"],
        "pe_2pct_maxwind": [60.0, "NA", 0.0, "NA"],
        "pe_5pct_maxwind": [40.0, 30.0, 0.0, "NA"],
    })


def _write_table(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    frame: pd.DataFrame,
    separator: str = "\t",
) -> Path:
    folder = tmp_path / "wind"
    folder.mkdir(exist_ok=True)
    path = folder / "TC_wind_exceedances.txt"
    frame.to_csv(path, sep=separator, index=False)
    monkeypatch.setattr(load_data, "HAZARDS_DIR", tmp_path)
    return path


@pytest.mark.parametrize("separator", ["\t", ",", " "])
def test_valid_wind_table_preserves_values_and_legacy_conversion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wind_table: pd.DataFrame,
    separator: str,
) -> None:
    path = _write_table(tmp_path, monkeypatch, wind_table, separator)
    expected = pd.read_csv(path, sep=r"\s+|,", engine="python")
    expected["fips"] = (
        expected.fips.astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(5)
    )
    for field in ["pe_1pct_maxwind", "pe_2pct_maxwind", "pe_5pct_maxwind"]:
        expected[field] = pd.to_numeric(expected[field], errors="coerce")
        expected[field + "_ms"] = expected[field] * 0.514444

    actual = load_data.load_tc_wind_exceedances()

    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    assert actual.fips.tolist() == ["51001", "01001", "01003", "01005"]
    assert np.isnan(actual.loc[1, "pe_2pct_maxwind_ms"])
    assert actual.loc[1, "pe_5pct_maxwind"] == 30.0
    assert actual.loc[2, "pe_5pct_maxwind_ms"] == 0.0
    assert actual.loc[3, ["pe_1pct_maxwind", "pe_2pct_maxwind", "pe_5pct_maxwind"]].isna().all()


@pytest.mark.parametrize("field", [
    "fips", "latitude", "longitude", "pe_1pct_maxwind",
    "pe_2pct_maxwind", "pe_5pct_maxwind",
])
def test_wind_table_requires_declared_fields(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wind_table: pd.DataFrame,
    field: str,
) -> None:
    path = _write_table(tmp_path, monkeypatch, wind_table.drop(columns=field))
    with pytest.raises(ValueError, match=field) as error:
        load_data.load_tc_wind_exceedances()
    assert str(path) in str(error.value)


@pytest.mark.parametrize("value", ["NA", "1", "100001", "AA001", "1001.5", "-1001", "1e3"])
def test_wind_table_rejects_malformed_county_identifiers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wind_table: pd.DataFrame,
    value: str,
) -> None:
    wind_table.loc[0, "fips"] = value
    path = _write_table(tmp_path, monkeypatch, wind_table)
    with pytest.raises(ValueError, match="fips") as error:
        load_data.load_tc_wind_exceedances()
    assert str(path) in str(error.value)


def test_wind_table_rejects_county_duplicates_after_normalization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wind_table: pd.DataFrame,
) -> None:
    wind_table.loc[0, "fips"] = "01001"
    _write_table(tmp_path, monkeypatch, wind_table)
    with pytest.raises(ValueError, match="duplicate.*01001"):
        load_data.load_tc_wind_exceedances()


@pytest.mark.parametrize("field", ["pe_1pct_maxwind", "pe_2pct_maxwind", "pe_5pct_maxwind"])
@pytest.mark.parametrize("value", ["invalid", "-1", "inf", "-inf"])
def test_wind_table_rejects_invalid_speed_instead_of_coercing_it_to_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wind_table: pd.DataFrame,
    field: str,
    value: str,
) -> None:
    wind_table.loc[0, field] = value
    path = _write_table(tmp_path, monkeypatch, wind_table)
    with pytest.raises(ValueError, match=field) as error:
        load_data.load_tc_wind_exceedances()
    assert str(path) in str(error.value)


@pytest.mark.parametrize(("field", "value"), [
    ("latitude", 91.0), ("latitude", -91.0), ("latitude", np.nan),
    ("longitude", 181.0), ("longitude", -181.0), ("longitude", np.inf),
])
def test_wind_table_rejects_invalid_centroid_coordinates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wind_table: pd.DataFrame,
    field: str,
    value: float,
) -> None:
    wind_table.loc[0, field] = value
    _write_table(tmp_path, monkeypatch, wind_table)
    with pytest.raises(ValueError, match=field):
        load_data.load_tc_wind_exceedances()


@pytest.mark.parametrize(("field", "row", "value"), [
    ("pe_2pct_maxwind", 0, 90.0),
    ("pe_5pct_maxwind", 0, 65.0),
    ("pe_5pct_maxwind", 1, 75.0),
])
def test_wind_table_checks_exceedance_order_even_across_missing_middle_value(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wind_table: pd.DataFrame,
    field: str,
    row: int,
    value: float,
) -> None:
    wind_table.loc[row, field] = value
    path = _write_table(tmp_path, monkeypatch, wind_table)
    with pytest.raises(ValueError, match="exceedance order") as error:
        load_data.load_tc_wind_exceedances()
    assert str(path) in str(error.value)


def test_wind_table_rejects_empty_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wind_table: pd.DataFrame,
) -> None:
    _write_table(tmp_path, monkeypatch, wind_table.iloc[:0])
    with pytest.raises(ValueError, match="empty"):
        load_data.load_tc_wind_exceedances()


@pytest.mark.parametrize("separator", ["\t", ","])
def test_blank_wind_cell_does_not_shift_later_columns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wind_table: pd.DataFrame,
    separator: str,
) -> None:
    wind_table.loc[0, "pe_2pct_maxwind"] = ""
    _write_table(tmp_path, monkeypatch, wind_table, separator)

    actual = load_data.load_tc_wind_exceedances()

    assert actual.loc[0, "pe_1pct_maxwind"] == 80.0
    assert pd.isna(actual.loc[0, "pe_2pct_maxwind"])
    assert actual.loc[0, "pe_5pct_maxwind"] == 40.0


def test_wind_table_requires_source_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(load_data, "HAZARDS_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="TC_wind_exceedances.txt"):
        load_data.load_tc_wind_exceedances()


def test_wind_table_rejects_extra_values_that_would_become_an_implicit_index(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wind_table: pd.DataFrame,
) -> None:
    path = _write_table(tmp_path, monkeypatch, wind_table)
    wind_table.to_csv(path, sep="\t", index=True, index_label=False)
    with pytest.raises(ValueError, match="malformed") as error:
        load_data.load_tc_wind_exceedances()
    assert str(path) in str(error.value)


def test_wind_table_rejects_file_without_header(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wind_table: pd.DataFrame,
) -> None:
    path = _write_table(tmp_path, monkeypatch, wind_table)
    path.write_text("")
    with pytest.raises(ValueError, match="empty"):
        load_data.load_tc_wind_exceedances()
