# scripts/hazard_landslide.py
# Role: compute landslide susceptibility exposure on the preprocessed power network
# Author: Dennies Bor
# Description: samples USGS n10 + lw landslide rasters at subs and nodes, combines them,
#              aggregates to lines, and writes augmented gdfs to data/hotspots/.

from __future__ import annotations

import argparse
import sys

import numpy as np
import rasterio

from configs import HOTSPOTS_DIR, get_logger
from utils import (
    aggregate_to_lines,
    load_landslide_rasters,
    load_lines,
    load_nodes,
    load_subs,
    sample_raster_at_points,
)

log = get_logger("hazard_landslide")

SUBS_OUT = HOTSPOTS_DIR / "subs_landslide.parquet"
LINES_OUT = HOTSPOTS_DIR / "lines_landslide.parquet"

extract_rasters = False


def _raster_meta(path):
    """Return raster CRS and nodata value."""
    with rasterio.open(path) as src:
        nodata = src.nodata if src.nodata is not None else 2147483647
        return src.crs, nodata


def main(*, force: bool = False) -> int:
    if not force and SUBS_OUT.exists() and LINES_OUT.exists():
        log.info("outputs exist; use --force to recompute")
        return 0

    n10_raster, lw_raster = load_landslide_rasters(extract=extract_rasters)

    nodes_ls = load_nodes()
    subs_ls = load_subs()
    lines = load_lines()

    for raster, col in ((n10_raster, "ls_n10"), (lw_raster, "ls_lw")):
        crs, nodata = _raster_meta(raster)

        nodes_ls = sample_raster_at_points(
            nodes_ls.to_crs(crs),
            raster,
            col,
            nodata=nodata,
        )
        subs_ls = sample_raster_at_points(
            subs_ls.to_crs(crs),
            raster,
            col,
            nodata=nodata,
        )

    # combined susceptibility score from the two USGS components
    nodes_ls["ls_susc"] = nodes_ls[["ls_n10", "ls_lw"]].mean(axis=1)
    subs_ls["ls_susc"] = subs_ls[["ls_n10", "ls_lw"]].mean(axis=1)

    line_agg = aggregate_to_lines(nodes_ls, "ls_susc", prefix="ls")
    lines_ls = lines.copy()
    lines_ls["line_id"] = lines_ls.index.astype(int)
    lines_ls = lines_ls.join(line_agg, on="line_id")

    HOTSPOTS_DIR.mkdir(parents=True, exist_ok=True)
    subs_ls.to_parquet(SUBS_OUT)
    lines_ls.to_parquet(LINES_OUT)

    p95_sub = subs_ls["ls_susc"].quantile(0.95)
    p95_line = lines_ls["ls_p95"].quantile(0.95)

    log.info(
        "landslide susc range (subs): %.1f - %.1f",
        subs_ls["ls_susc"].min(),
        subs_ls["ls_susc"].max(),
    )
    log.info(
        "sub hotspots: %d (>=%.2f); line hotspots: %d (>=%.2f)",
        int((subs_ls["ls_susc"] >= p95_sub).sum()),
        p95_sub,
        int((lines_ls["ls_p95"] >= p95_line).sum()),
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
