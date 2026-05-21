# utils/load_data.py
# Role: read-only loaders for preprocessed network artifacts and hazard inputs
# Author: Dennies Bor
# Description: thin parquet readers. Writers live in preprocess/. Fail loud if missing.

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import geopandas as gpd
import pandas as pd

from configs import AQUEDUCT_DIR, NETWORK_DIR, WGS84, get_logger, HAZARDS_DIR, US_GEO_DIR, FREEZING_RAIN_DIR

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
    pattern = f"**/inun{kind}*rp{return_period:04d}*.tif"
    matches = sorted(AQUEDUCT_DIR.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"no aqueduct file matching {pattern}")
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

    if extract:
        _unzip_if_needed(conus_zip, conus_dir)

    pga_path = conus_dir / "vs30-760" / "PGA" / "map.csv"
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
        log.warning("multiple tornado shapefiles matched; using %s", matches[0].name)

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
    """NOAA tropical cyclone wind exceedance table."""
    path = HAZARDS_DIR / "wind" / "TC_wind_exceedances.txt"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing")

    tc = pd.read_csv(path, sep=r"\s+|,", engine="python")
    tc.columns = [c.strip() for c in tc.columns]

    if "fips" not in tc.columns:
        raise ValueError(f"{path} missing fips column")

    tc["fips"] = (
        tc["fips"]
        .astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(5)
    )

    for col in ["pe_1pct_maxwind", "pe_2pct_maxwind", "pe_5pct_maxwind", "latitude", "longitude"]:
        if col in tc.columns:
            tc[col] = pd.to_numeric(tc[col], errors="coerce")

    for col in ["pe_1pct_maxwind", "pe_2pct_maxwind", "pe_5pct_maxwind"]:
        if col in tc.columns:
            tc[f"{col}_ms"] = tc[col] * 0.514444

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
