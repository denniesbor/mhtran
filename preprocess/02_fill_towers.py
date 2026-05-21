# preprocess/02_fill_towers.py
# Role: match OSM towers to transmission lines and infill gaps with synthetic points
# Author: Dennies Bor
# Description: stage 2 of network prep. Reads lines.parquet (from 01) + OSM tower geojson.
#              Writes data/network/nodes.parquet -- the canonical point set every
#              hazard script consumes. CRS is EPSG:5070.

from __future__ import annotations

import argparse
import sys

import geopandas as gpd

from configs import NETWORK_DIR, OSM_DIR, get_logger
from utils.geom import fill_towers_with_synthetic, match_towers_to_lines

log = get_logger("02_fill_towers")

LINES_IN = NETWORK_DIR / "lines.parquet"
TOWERS_GEOJSON = OSM_DIR / "us_power_towers.geojson"
NODES_OUT = NETWORK_DIR / "nodes.parquet"

METRIC_CRS = "EPSG:5070"


def main(
    *,
    buffer_m: float = 250.0,
    spacing_m: float = 200.0,
    max_gap_m: float = 400.0,
    dedup_m: float = 50.0,
    max_workers: int = 12,
    force: bool = False,
) -> int:
    if not force and NODES_OUT.exists():
        log.info("output exists; use --force to rebuild")
        return 0
    if not LINES_IN.exists():
        log.error("missing %s -- run 01_build_network.py first", LINES_IN)
        return 1
    if not TOWERS_GEOJSON.exists():
        log.error("missing %s -- run osmium extract first", TOWERS_GEOJSON)
        return 1

    lines = gpd.read_parquet(LINES_IN)
    towers = gpd.read_file(TOWERS_GEOJSON)[["geometry"]]
    log.info("inputs: %d lines, %d OSM towers", len(lines), len(towers))

    matched = match_towers_to_lines(
        lines, towers, metric_crs=METRIC_CRS, buffer_m=buffer_m
    )
    lines_m = lines.to_crs(METRIC_CRS)
    nodes = fill_towers_with_synthetic(
        lines_m,
        matched,
        spacing_m=spacing_m,
        max_gap_m=max_gap_m,
        dedup_m=dedup_m,
        max_workers=max_workers,
    )
    nodes.to_parquet(NODES_OUT)
    log.info("wrote %s (%d nodes)", NODES_OUT.name, len(nodes))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--buffer-m", type=float, default=250.0)
    ap.add_argument("--spacing-m", type=float, default=200.0)
    ap.add_argument("--max-gap-m", type=float, default=400.0)
    ap.add_argument("--dedup-m", type=float, default=50.0)
    ap.add_argument("--max-workers", type=int, default=12)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    sys.exit(
        main(
            buffer_m=a.buffer_m,
            spacing_m=a.spacing_m,
            max_gap_m=a.max_gap_m,
            dedup_m=a.dedup_m,
            max_workers=a.max_workers,
            force=a.force,
        )
    )
