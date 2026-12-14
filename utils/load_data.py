# utils/load_data.py
# Role: read-only loaders for preprocessed network artifacts and hazard inputs
# Author: Dennies Bor
# Description: thin parquet readers. Writers live in preprocess/. Fail loud if missing.

from __future__ import annotations

import csv
import re
import sys
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from configs import AQUEDUCT_DIR
from configs import FREEZING_RAIN_DIR
from configs import HAZARDS_DIR
from configs import NETWORK_DIR
from configs import US_GEO_DIR
from configs import WGS84
from configs import get_logger
from .risk import EARTHQUAKE_PGA_LEVELS_G
from .risk import earthquake_pga_rate_column

log = get_logger(__name__)


def load_subs() -> gpd.GeoDataFrame:
    """Preprocessed substations (EPSG:4326)."""
    path = NETWORK_DIR / "subs.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing -- run preprocess/01_build_network.py")
    subs = gpd.read_parquet(path)
    log.info("subs: %d", len(subs))
    return subs


def load_lines() -> gpd.GeoDataFrame:
    """Preprocessed transmission lines (EPSG:4326)."""
    path = NETWORK_DIR / "lines.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing -- run preprocess/01_build_network.py")
    lines = gpd.read_parquet(path)
    log.info("lines: %d", len(lines))
    return lines


def load_nodes() -> gpd.GeoDataFrame:
    """Preprocessed real + synthetic tower nodes (EPSG:5070)."""
    path = NETWORK_DIR / "nodes.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing -- run preprocess/02_fill_towers.py")
    nodes = gpd.read_parquet(path)
    log.info("nodes: %d %s", len(nodes), nodes["node_type"].value_counts().to_dict())
    return nodes


def load_aqueduct_rp(return_period: int = 100, kind: str = "river") -> Path:
    """Path to Aqueduct flood-depth tif. kind: 'river' or 'coast'."""
    if kind not in {"river", "coast"}:
        raise ValueError(f"unsupported Aqueduct flood kind: {kind}")
    if isinstance(return_period, bool) or not isinstance(return_period, int) or return_period <= 0:
        raise ValueError(f"Aqueduct return period must be a positive integer: {return_period}")
    pattern = f"**/inun{kind}*_rp*.tif"
    matches = []
    for path in sorted(AQUEDUCT_DIR.glob(pattern)):
        period = re.search(r"_rp(\d+)(?:_|\.tif$)", path.name)
        if period is not None and int(period.group(1)) == return_period:
            matches.append(path)
    if not matches:
        raise FileNotFoundError(
            f"{AQUEDUCT_DIR}: no Aqueduct {kind} raster for return period {return_period}"
        )
    if len(matches) != 1:
        raise ValueError(
            f"{AQUEDUCT_DIR}: ambiguous Aqueduct {kind} return period "
            f"{return_period}, select a source vintage explicitly: {matches}"
        )
    log.info("aqueduct %s rp%d -> %s", kind, return_period, matches[0].name)
    return matches[0]


def _unzip_if_needed(zip_path: Path, out_dir: Path) -> None:
    """Extract a zip only when the target dir has no tif files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if list(out_dir.rglob("*.tif")):
        return
    if not zip_path.exists():
        raise FileNotFoundError(f"{zip_path} missing")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(out_dir)


def load_landslide_rasters(extract: bool = True) -> tuple[Path, Path]:
    """Paths to USGS n10 and lw landslide susceptibility rasters."""
    landslide_dir = HAZARDS_DIR / "landslide"

    n10_zip = landslide_dir / "n10_susc.zip"
    lw_zip = landslide_dir / "lw_susc.zip"

    n10_dir = landslide_dir / "n10_susc"
    lw_dir = landslide_dir / "lw_susc"

    if extract:
        _unzip_if_needed(n10_zip, n10_dir)
        _unzip_if_needed(lw_zip, lw_dir)

    n10_tifs = sorted(n10_dir.rglob("*.tif"))
    lw_tifs = sorted(lw_dir.rglob("*.tif"))

    if not n10_tifs:
        raise FileNotFoundError(f"no n10 tif found under {n10_dir}")
    if not lw_tifs:
        raise FileNotFoundError(f"no lw tif found under {lw_dir}")

    n10_raster = next((p for p in n10_tifs if p.name == "n10_conus.tif"), n10_tifs[0])
    lw_raster = next((p for p in lw_tifs if p.name == "lw_conus.tif"), lw_tifs[0])

    log.info("landslide n10 -> %s", n10_raster.name)
    log.info("landslide lw  -> %s", lw_raster.name)
    return n10_raster, lw_raster


def load_seismic_pga_map(extract: bool = True) -> gpd.GeoDataFrame:
    """USGS NSHM CONUS PGA map as points in EPSG:4326."""
    seis_dir = HAZARDS_DIR / "seismic"
    conus_zip = seis_dir / "hazard_output_CONUS.zip"
    conus_dir = seis_dir / "hazard_output_CONUS"

    pga_path = conus_dir / "vs30-760" / "PGA" / "map.csv"
    if extract and not pga_path.is_file():
        _unzip_if_needed(conus_zip, conus_dir)
    if not pga_path.exists():
        raise FileNotFoundError(f"{pga_path} missing")

    df = pd.read_csv(pga_path)
    required = {"lon", "lat", "475"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{pga_path} missing columns: {sorted(missing)}")

    df["475"] = pd.to_numeric(df["475"], errors="coerce")
    gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["lon"], df["lat"]),
        crs=WGS84,
    )

    log.info("seismic PGA map: %d points from %s", len(gdf), pga_path.name)
    return gdf


def load_seismic_pga_curves(extract: bool = True) -> gpd.GeoDataFrame:
    """USGS NSHM PGA annual exceedance curves as points in EPSG:4326."""
    seis_dir = HAZARDS_DIR / "seismic"
    conus_zip = seis_dir / "hazard_output_CONUS.zip"
    conus_dir = seis_dir / "hazard_output_CONUS"

    pga_dir = conus_dir / "vs30-760" / "PGA"
    curve_path = pga_dir / "curves.csv"
    map_path = pga_dir / "map.csv"
    if extract and not all(path.is_file() for path in (curve_path, map_path)):
        _unzip_if_needed(conus_zip, conus_dir)
    for path in (curve_path, map_path):
        if not path.exists():
            raise FileNotFoundError(f"{path} missing")

    curves = pd.read_csv(curve_path)
    source_columns = tuple(
        column for column in curves.columns if column not in {"lon", "lat"}
    )
    try:
        source_levels = tuple(float(column) for column in source_columns)
    except ValueError as error:
        raise ValueError(
            f"{curve_path} has a nonnumeric PGA level column"
        ) from error
    if source_levels != EARTHQUAKE_PGA_LEVELS_G:
        raise ValueError(
            f"{curve_path} PGA levels do not match the risk contract"
        )

    pga_map = pd.read_csv(map_path, usecols=["lon", "lat", "475"])
    if not curves[["lon", "lat"]].equals(pga_map[["lon", "lat"]]):
        raise ValueError(
            "USGS PGA map and curve coordinates are not aligned"
        )

    rename = {
        source: earthquake_pga_rate_column(level)
        for source, level in zip(
            source_columns,
            EARTHQUAKE_PGA_LEVELS_G,
            strict=True,
        )
    }
    curves = curves.rename(columns=rename)
    rate_columns = list(rename.values())
    for column in rate_columns:
        curves[column] = pd.to_numeric(curves[column], errors="coerce")
    rates = curves[rate_columns].to_numpy(dtype=float)
    invalid = ~np.isfinite(rates) | (rates < 0)
    if invalid.any():
        raise ValueError(
            f"{curve_path} contains {int(invalid.sum())} invalid annual rates"
        )
    if (np.diff(rates, axis=1) >= 0).any():
        raise ValueError(
            f"{curve_path} annual rates must decrease as PGA increases"
        )

    curves["pga_475"] = pd.to_numeric(pga_map["475"], errors="coerce")
    invalid_pga = ~np.isfinite(curves["pga_475"]) | (curves["pga_475"] < 0)
    if invalid_pga.any():
        raise ValueError(
            f"{map_path} contains {int(invalid_pga.sum())} invalid PGA values"
        )

    gdf = gpd.GeoDataFrame(
        curves,
        geometry=gpd.points_from_xy(curves["lon"], curves["lat"]),
        crs=WGS84,
    )
    log.info(
        "seismic PGA curves: %d points, %d levels from %s",
        len(gdf),
        len(rate_columns),
        curve_path.name,
    )
    return gdf


def load_wildfire_rasters(extract: bool = True) -> tuple[Path, Path]:
    """Paths to USFS WHP 2023 continuous and class CONUS rasters."""
    wild_dir = HAZARDS_DIR / "wildfire"
    wild_zip = wild_dir / "whp_2023_270m.zip"
    wild_extract_dir = wild_dir / "Data"
    wild_tif_dir = wild_extract_dir / "whp2023_GeoTIF"

    if extract and not list(wild_extract_dir.rglob("*.tif")):
        if not wild_zip.exists():
            raise FileNotFoundError(f"{wild_zip} missing")
        with zipfile.ZipFile(wild_zip, "r") as z:
            z.extractall(wild_zip.parent)

    whp_cnt = wild_tif_dir / "whp2023_cnt_conus.tif"
    whp_cls = wild_tif_dir / "whp2023_cls_conus.tif"

    if not whp_cnt.exists():
        raise FileNotFoundError(f"{whp_cnt} missing")
    if not whp_cls.exists():
        raise FileNotFoundError(f"{whp_cls} missing")

    log.info("wildfire whp cnt -> %s", whp_cnt.name)
    log.info("wildfire whp cls -> %s", whp_cls.name)
    return whp_cnt, whp_cls


def load_hail_rasters(extract: bool = True) -> tuple[Path, Path]:
    """Paths to processed hail annual-rate and max-magnitude rasters."""
    hail_dir = HAZARDS_DIR / "hail"
    hail_zip = hail_dir / "hail_paths_1955_2024.zip"

    if extract and not list(hail_dir.rglob("*.shp")) and hail_zip.exists():
        with zipfile.ZipFile(hail_zip, "r") as z:
            z.extractall(hail_dir)

    rate_path = hail_dir / "processed" / "hail_annual_rate_10km.tif"
    maxmag_path = hail_dir / "processed" / "hail_maxmag_10km.tif"

    if not rate_path.exists():
        raise FileNotFoundError(f"{rate_path} missing")
    if not maxmag_path.exists():
        raise FileNotFoundError(f"{maxmag_path} missing")

    log.info("hail rate -> %s", rate_path.name)
    log.info("hail maxmag -> %s", maxmag_path.name)
    return rate_path, maxmag_path


def load_tornado_tracks() -> gpd.GeoDataFrame:
    """Raw SPC tornado track shapefile from data/hazards/tornado."""
    torn_dir = HAZARDS_DIR / "tornado"
    matches = sorted(torn_dir.rglob("*.shp"))

    if not matches:
        raise FileNotFoundError(f"no tornado shapefile found under {torn_dir}")

    if len(matches) > 1:
        log.warning("multiple tornado shapefiles matched, using %s", matches[0].name)

    torn = gpd.read_file(matches[0])
    log.info("tornado tracks: %d from %s", len(torn), matches[0].name)
    return torn

def load_lightning_climo() -> Path:
    """Path to LIS/OTD annual lightning climatology NetCDF."""
    path = HAZARDS_DIR / "lightning" / "lis_otd_annual_climo.nc"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing")
    log.info("lightning climatology -> %s", path.name)
    return path

def load_tc_wind_exceedances() -> pd.DataFrame:
    """Load the supplied county table derived from Bloemendaal modeling.

    Winds are 1 minute sustained speeds in knots. Coordinates identify county
    centroids weighted by population. Source version, temporal probability
    basis, and NA meaning are unconfirmed. Missing estimates remain missing.
    The conversion to m/s does not change the wind averaging interval.
    """
    path = HAZARDS_DIR / "wind" / "TC_wind_exceedances.txt"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing")

    try:
        with path.open(encoding="utf-8-sig") as source:
            header = source.readline()
            # Collapsing whitespace in a tabular file shifts empty cells.
            if "\t" in header:
                separator = "\t"
            elif "," in header:
                separator = ","
            else:
                separator = r"\s+"
            source.seek(0)
            if separator in ("\t", ","):
                rows = csv.reader(source, delimiter=separator, strict=True)
            else:
                rows = (line.split() for line in source)
            field_count = len(next(rows, []))
            for row_number, row in enumerate(rows, start=2):
                if row and len(row) != field_count:
                    raise ValueError(
                        f"{path}: malformed wind row {row_number}, expected "
                        f"{field_count} fields, found {len(row)}"
                    )
            source.seek(0)
            tc = pd.read_csv(
                source, sep=separator, engine="python", dtype={"fips": str},
            )
    except pd.errors.EmptyDataError as error:
        raise ValueError(f"{path}: empty wind exceedance table") from error
    except (csv.Error, pd.errors.ParserError) as error:
        raise ValueError(f"{path}: malformed wind exceedance table") from error
    tc.columns = [c.strip() for c in tc.columns]
    wind_columns = ("pe_1pct_maxwind", "pe_2pct_maxwind", "pe_5pct_maxwind")
    required = ("fips", "latitude", "longitude", *wind_columns)
    missing = [column for column in required if column not in tc.columns]
    if missing:
        raise ValueError(f"{path}: wind exceedance table missing columns {missing}")
    if tc.empty:
        raise ValueError(f"{path}: empty wind exceedance table")

    identifiers = (
        tc["fips"]
        .astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )
    invalid = ~identifiers.str.fullmatch(r"[0-9]{4,5}")
    if invalid.any():
        raise ValueError(
            f"{path}: invalid wind fips {identifiers[invalid].head().tolist()}, "
            "expected four or five digits before padding to five"
        )
    tc["fips"] = identifiers.str.zfill(5)
    duplicate = tc["fips"].duplicated(keep=False)
    if duplicate.any():
        raise ValueError(
            f"{path}: duplicate wind fips {tc.loc[duplicate, 'fips'].head().tolist()}"
        )

    for column, bound in (("latitude", 90), ("longitude", 180)):
        values = pd.to_numeric(tc[column], errors="coerce")
        invalid = ~np.isfinite(values) | ~values.between(-bound, bound)
        if invalid.any():
            raise ValueError(
                f"{path}: invalid wind {column} at fips "
                f"{tc.loc[invalid, 'fips'].head().tolist()}, "
                f"expected finite coordinates between {-bound} and {bound} degrees"
            )
        tc[column] = values

    for column in wind_columns:
        values = pd.to_numeric(tc[column], errors="coerce")
        malformed = tc[column].notna() & values.isna()
        invalid = malformed | (
            values.notna() & (~np.isfinite(values) | values.lt(0))
        )
        if invalid.any():
            raise ValueError(
                f"{path}: invalid wind {column} at fips "
                f"{tc.loc[invalid, 'fips'].head().tolist()}, "
                "expected finite nonnegative knots or a missing estimate"
            )
        tc[column] = values

    for index, upper in enumerate(wind_columns):
        for lower in wind_columns[index + 1:]:
            invalid = (
                tc[upper].notna() & tc[lower].notna() & tc[upper].lt(tc[lower])
            )
            if invalid.any():
                raise ValueError(
                    f"{path}: invalid wind exceedance order, expected {upper} >= "
                    f"{lower} at fips {tc.loc[invalid, 'fips'].head().tolist()}"
                )

    for column in wind_columns:
        tc[f"{column}_ms"] = tc[column] * 0.514444
        log.info(
            "tc wind %s: %d missing estimates retained",
            column,
            tc[column].isna().sum(),
        )

    log.info("tc wind exceedances: %d rows from %s", len(tc), path.name)
    return tc


def load_us_counties_2020() -> gpd.GeoDataFrame:
    """US Census 2020 county polygons."""
    path = US_GEO_DIR / "cb_2020_us_county_500k.zip"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing")

    counties = gpd.read_file(path)
    log.info("us counties: %d from %s", len(counties), path.name)
    return counties

def load_states() -> gpd.GeoDataFrame:
    """US Census 2020 state polygons."""
    path = US_GEO_DIR / "cb_2020_us_state_500k.zip"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing")

    states = gpd.read_file(path)
    log.info("us states: %d from %s", len(states), path.name)
    return states

def load_fzg_atlas(sheet_name: str = "State_Summary") -> pd.DataFrame:
    """Coburn et al. (2024) freezing-rain + wind-gust hazard atlas.

    Sheets: 'Hazard_Summary' (per-station, 883 ASOS) and 'State_Summary'
    (per-state 50-yr return period R_eq, G, SPI).

    Source: Coburn, J., Barthelmie, R. J., & Pryor, S. C. (2024).
            Environmental Research Letters, 19(4), 044016.
            https://doi.org/10.1088/1748-9326/ad30a4
    Data:   https://zenodo.org/records/10080809
    """
    path = FREEZING_RAIN_DIR / "Hazard_Atlas.xlsx"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing")

    df = pd.read_excel(path, sheet_name=sheet_name)
    log.info("fzg atlas (%s): %d rows from %s", sheet_name, len(df), path.name)
    return df


def _main() -> int:
    subs, lines, nodes = load_subs(), load_lines(), load_nodes()
    log.info("subs=%d lines=%d nodes=%d", len(subs), len(lines), len(nodes))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
