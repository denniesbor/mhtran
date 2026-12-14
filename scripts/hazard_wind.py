# scripts/hazard_wind.py
# Role: compute tropical cyclone wind exposure on the preprocessed power network
# Author: Dennies Bor
# Description: joins supplied county TC exceedances derived from Bloemendaal
#              modeling to assets. Speeds are 1 minute sustained winds in knots.
#              Aggregates the 1 percent field to lines and writes hotspots.

from __future__ import annotations

import argparse
import sys

import geopandas as gpd
import numpy as np

from configs import HAZARDS_DIR, HOTSPOTS_DIR, NETWORK_DIR, US_GEO_DIR, get_logger
from utils import (
    ArtifactSet,
    atomic_write_parquet,
    load_lines,
    load_nodes,
    load_subs,
    load_tc_wind_exceedances,
    load_us_counties_2020,
)

log = get_logger("hazard_wind")

SUBS_OUT = HOTSPOTS_DIR / "subs_wind.parquet"
LINES_OUT = HOTSPOTS_DIR / "lines_wind.parquet"


def _artifacts() -> ArtifactSet:
    return ArtifactSet.for_module(
        __file__,
        outputs=(SUBS_OUT, LINES_OUT),
        dependencies=(NETWORK_DIR, HAZARDS_DIR / "wind", US_GEO_DIR),
    )


CONTIGUOUS_FIPS = [
    "01", "04", "05", "06", "08", "09", "10", "11", "12", "13",
    "16", "17", "18", "19", "20", "21", "22", "23", "24", "25",
    "26", "27", "28", "29", "30", "31", "32", "33", "34", "35",
    "36", "37", "38", "39", "40", "41", "42", "44", "45", "46",
    "47", "48", "49", "50", "51", "53", "54", "55", "56",
]

WIND_COLS = [
    "GEOID",
    "pe_1pct_maxwind",
    "pe_1pct_maxwind_ms",
    "pe_2pct_maxwind",
    "pe_2pct_maxwind_ms",
    "pe_5pct_maxwind",
    "pe_5pct_maxwind_ms",
    "geometry",
]


def _county_wind() -> gpd.GeoDataFrame:
    """County polygons with TC wind exceedance columns joined by FIPS."""
    tc = load_tc_wind_exceedances()
    counties = load_us_counties_2020()

    counties = counties[counties["STATEFP"].isin(CONTIGUOUS_FIPS)].copy()
    counties_wind = counties.merge(tc, left_on="GEOID", right_on="fips", how="left")

    missing = [c for c in WIND_COLS if c not in counties_wind.columns]
    if missing:
        raise ValueError(f"county wind data missing columns: {missing}")

    log.info(
        "counties: %d; with wind data: %d",
        len(counties_wind),
        int(counties_wind["pe_1pct_maxwind"].notna().sum()),
    )
    return counties_wind[WIND_COLS].copy()


def main(*, force: bool = False) -> int:
    artifacts = _artifacts()
    if not force and artifacts.is_current():
        log.info("outputs current from dependency manifest")
        return 0

    nodes = load_nodes()
    subs = load_subs().to_crs(nodes.crs)
    lines = load_lines().to_crs(nodes.crs)
    counties_wind = _county_wind().to_crs(nodes.crs)

    subs_wind = gpd.sjoin(
        subs,
        counties_wind,
        how="left",
        predicate="within",
    ).drop(columns="index_right")

    nodes_wind = gpd.sjoin(
        nodes,
        counties_wind,
        how="left",
        predicate="within",
    ).drop(columns="index_right")

    line_wind = (
        nodes_wind.dropna(subset=["pe_1pct_maxwind_ms"])
        .groupby("line_id")
        .agg(
            wind_mean=("pe_1pct_maxwind_ms", "mean"),
            wind_max=("pe_1pct_maxwind_ms", "max"),
            wind_p95=("pe_1pct_maxwind_ms", lambda x: np.nanpercentile(x, 95)),
        )
    )

    lines_wind = lines.copy()
    lines_wind["line_id"] = lines_wind.index.astype(int)
    lines_wind = lines_wind.join(line_wind, on="line_id")

    HOTSPOTS_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(subs_wind, SUBS_OUT)
    atomic_write_parquet(lines_wind, LINES_OUT)
    artifacts.write_manifest()

    p95_sub = subs_wind["pe_1pct_maxwind_ms"].quantile(0.95)
    p95_line = lines_wind["wind_p95"].quantile(0.95)

    log.info(
        "subs with wind: %d / %d",
        int(subs_wind["pe_1pct_maxwind_ms"].notna().sum()),
        len(subs_wind),
    )
    log.info(
        "nodes with wind: %d / %d",
        int(nodes_wind["pe_1pct_maxwind_ms"].notna().sum()),
        len(nodes_wind),
    )
    log.info(
        "sub hotspots: %d (>=%.1f m/s); line hotspots: %d (>=%.1f m/s)",
        int((subs_wind["pe_1pct_maxwind_ms"] >= p95_sub).sum()),
        p95_sub,
        int((lines_wind["wind_p95"] >= p95_line).sum()),
        p95_line,
    )
    log.info("wrote %s, %s", SUBS_OUT.name, LINES_OUT.name)
    return 0


def cli() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    sys.exit(main(force=ap.parse_args().force))


if __name__ == "__main__":
    cli()
