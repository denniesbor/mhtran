# preprocess/01_build_network.py
# Role: convert C-SWIM preprocessed grid to multi-hazard network parquets
# Author: Dennies Bor
# Description: reads grid_processed/ss_df.pkl (11,094 EHV substations, connectivity
#              built by spatial buffer join in c-swim/preprocess/08_p_power_grid.py)
#              and grid_processed/tl_gdf_subset.pkl (13,908 EHV lines).
#              Line lengths computed in EPSG:5070 (Albers Equal Area, metres) for
#              accurate km values. Writes data/network/{subs,lines}.parquet.
#              Run with conda env active: conda run -n mh python preprocess/01_build_network.py

from __future__ import annotations

import argparse
import pickle
import sys

import geopandas as gpd

from configs import CSWIM_GRID_DIR, EQUAL_AREA_CRS, NETWORK_DIR, WGS84, get_logger

log = get_logger("01_build_network")

SUBS_OUT = NETWORK_DIR / "subs.parquet"
LINES_OUT = NETWORK_DIR / "lines.parquet"


def main(force: bool = False) -> int:
    if not force and SUBS_OUT.exists() and LINES_OUT.exists():
        log.info("outputs exist; use --force to rebuild")
        return 0

    with open(CSWIM_GRID_DIR / "ss_df.pkl", "rb") as f:
        ss_df = pickle.load(f)
    ss_df = ss_df.drop_duplicates("SS_ID").reset_index(drop=True)
    subs = gpd.GeoDataFrame(
        ss_df,
        geometry=gpd.points_from_xy(ss_df["lon"], ss_df["lat"]),
        crs=WGS84,
    )
    log.info("substations: %d", len(subs))

    with open(CSWIM_GRID_DIR / "tl_gdf_subset.pkl", "rb") as f:
        tl = pickle.load(f)
    tl = tl.set_geometry("geometry").rename(
        columns={"LINE_ID": "name", "LINE_VOLTAGE": "V"}
    )
    if tl.crs is None:
        tl = tl.set_crs(WGS84)

    tl["length"] = tl.to_crs(EQUAL_AREA_CRS).geometry.length / 1000.0
    lines = tl[["name", "V", "length", "geometry"]].reset_index(drop=True)
    log.info(
        "lines: %d | total length %.0f km | mean %.1f km",
        len(lines),
        lines["length"].sum(),
        lines["length"].mean(),
    )

    NETWORK_DIR.mkdir(parents=True, exist_ok=True)
    subs.to_parquet(SUBS_OUT)
    lines.to_parquet(LINES_OUT)
    log.info("wrote %s, %s", SUBS_OUT.name, LINES_OUT.name)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    sys.exit(main(force=ap.parse_args().force))