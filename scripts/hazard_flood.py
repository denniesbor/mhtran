# scripts/hazard_flood.py
# Role: compute flood depth exposure on the preprocessed power network
# Author: Dennies Bor
# Description: samples Aqueduct flood-depth raster at subs and nodes, aggregates to lines,
#              writes augmented gdfs to data/hotspots/. Viz is in viz/flood_hazard.py.

from __future__ import annotations

import argparse
import sys

import rasterio

from configs import HOTSPOTS_DIR, get_logger
from utils import (
    aggregate_to_lines,
    load_aqueduct_rp,
    load_lines,
    load_nodes,
    load_subs,
    sample_raster_at_points,
)

log = get_logger("hazard_flood")

SUBS_OUT = HOTSPOTS_DIR / "subs_flood.parquet"
LINES_OUT = HOTSPOTS_DIR / "lines_flood.parquet"


def main(*, return_period: int = 100, kind: str = "river", force: bool = False) -> int:
    if not force and SUBS_OUT.exists() and LINES_OUT.exists():
        log.info("outputs exist; use --force to recompute")
        return 0

    aq_path = load_aqueduct_rp(return_period=return_period, kind=kind)
    with rasterio.open(aq_path) as src:
        aq_crs, aq_nodata = src.crs, src.nodata

    subs = load_subs().to_crs(aq_crs)
    nodes = load_nodes().to_crs(aq_crs)
    lines = load_lines()

    subs_flood = sample_raster_at_points(
        subs, aq_path, "flood_depth_m", nodata=aq_nodata
    )
    nodes_flood = sample_raster_at_points(
        nodes, aq_path, "flood_depth_m", nodata=aq_nodata
    )

    # clip negative depths (raster artifacts)
    subs_flood["flood_depth_m"] = subs_flood["flood_depth_m"].clip(lower=0)
    nodes_flood["flood_depth_m"] = nodes_flood["flood_depth_m"].clip(lower=0)

    # aggregate node depths to lines
    line_agg = aggregate_to_lines(nodes_flood, "flood_depth_m", prefix="flood")
    lines_flood = lines.copy()
    lines_flood["line_id"] = lines_flood.index.astype(int)
    lines_flood = lines_flood.join(line_agg, on="line_id")

    HOTSPOTS_DIR.mkdir(parents=True, exist_ok=True)
    subs_flood.to_parquet(SUBS_OUT)
    lines_flood.to_parquet(LINES_OUT)

    # summary
    p95_sub = subs_flood["flood_depth_m"].quantile(0.95)
    p95_line = lines_flood["flood_p95"].quantile(0.95)
    log.info(
        "depth range (subs): %.3f - %.3f m",
        subs_flood["flood_depth_m"].min(),
        subs_flood["flood_depth_m"].max(),
    )
    log.info(
        "sub hotspots: %d (>=%.3fm); line hotspots: %d (>=%.3fm)",
        int((subs_flood["flood_depth_m"] >= p95_sub).sum()),
        p95_sub,
        int((lines_flood["flood_p95"] >= p95_line).sum()),
        p95_line,
    )
    log.info("wrote %s, %s", SUBS_OUT.name, LINES_OUT.name)
    return 0

def cli() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--return-period", type=int, default=100)
    ap.add_argument("--kind", choices=["river", "coast"], default="river")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    sys.exit(main(return_period=a.return_period, kind=a.kind, force=a.force))   
    
if __name__ == "__main__":
    cli()