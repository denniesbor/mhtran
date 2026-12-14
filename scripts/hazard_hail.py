# scripts/hazard_hail.py
# Role: compute hail hazard exposure on the preprocessed power network
# Author: Dennies Bor
# Description: samples annual hail rate and max magnitude rasters at subs and nodes,
#              aggregates node values to lines, and writes augmented gdfs to data/hotspots/.

from __future__ import annotations

import argparse
import sys

import numpy as np
import rasterio

from configs import HAZARDS_DIR, HOTSPOTS_DIR, NETWORK_DIR, get_logger
from utils import (
    ArtifactSet,
    atomic_write_parquet,
    load_hail_rasters,
    load_lines,
    load_nodes,
    load_subs,
    sample_raster_at_points,
)

log = get_logger("hazard_hail")

SUBS_OUT = HOTSPOTS_DIR / "subs_hail.parquet"
LINES_OUT = HOTSPOTS_DIR / "lines_hail.parquet"


def _artifacts() -> ArtifactSet:
    return ArtifactSet.for_module(
        __file__,
        outputs=(SUBS_OUT, LINES_OUT),
        dependencies=(NETWORK_DIR, HAZARDS_DIR / "hail"),
    )


def _raster_meta(path):
    """Return raster CRS and nodata value."""
    with rasterio.open(path) as src:
        return src.crs, src.nodata


def main(*, force: bool = False) -> int:
    artifacts = _artifacts()
    if not force and artifacts.is_current():
        log.info("outputs current from dependency manifest")
        return 0

    rate_path, maxmag_path = load_hail_rasters()

    rate_crs, rate_nodata = _raster_meta(rate_path)
    maxmag_crs, maxmag_nodata = _raster_meta(maxmag_path)

    if rate_crs != maxmag_crs:
        raise ValueError(f"hail raster CRS mismatch: {rate_crs} vs {maxmag_crs}")

    subs = load_subs().to_crs(rate_crs)
    nodes = load_nodes().to_crs(rate_crs)
    lines = load_lines()

    subs_hail = sample_raster_at_points(
        subs,
        rate_path,
        "hail_rate",
        nodata=rate_nodata,
    )
    subs_hail = sample_raster_at_points(
        subs_hail.to_crs(maxmag_crs),
        maxmag_path,
        "hail_maxmag",
        nodata=maxmag_nodata,
    )

    nodes_hail = sample_raster_at_points(
        nodes,
        rate_path,
        "hail_rate",
        nodata=rate_nodata,
    )
    nodes_hail = sample_raster_at_points(
        nodes_hail.to_crs(maxmag_crs),
        maxmag_path,
        "hail_maxmag",
        nodata=maxmag_nodata,
    )

    line_hail = (
        nodes_hail.dropna(subset=["hail_rate"])
        .groupby("line_id")
        .agg(
            hail_rate_mean=("hail_rate", "mean"),
            hail_rate_max=("hail_rate", "max"),
            hail_rate_p95=("hail_rate", lambda x: np.nanpercentile(x, 95)),
            hail_maxmag_mean=("hail_maxmag", "mean"),
            hail_maxmag_max=("hail_maxmag", "max"),
        )
    )

    lines_hail = lines.copy()
    lines_hail["line_id"] = lines_hail.index.astype(int)
    lines_hail = lines_hail.join(line_hail, on="line_id")

    HOTSPOTS_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(subs_hail, SUBS_OUT)
    atomic_write_parquet(lines_hail, LINES_OUT)
    artifacts.write_manifest()

    p95_sub = subs_hail["hail_rate"].quantile(0.95)
    p95_line = lines_hail["hail_rate_p95"].quantile(0.95)

    log.info(
        "hail rate range (subs): %.3f - %.3f events/yr",
        subs_hail["hail_rate"].min(),
        subs_hail["hail_rate"].max(),
    )
    log.info(
        "hail maxmag range (subs): %.2f - %.2f in",
        subs_hail["hail_maxmag"].min(),
        subs_hail["hail_maxmag"].max(),
    )
    log.info(
        "sub hotspots: %d (>=%.3f events/yr); line hotspots: %d (>=%.3f events/yr)",
        int((subs_hail["hail_rate"] >= p95_sub).sum()),
        p95_sub,
        int((lines_hail["hail_rate_p95"] >= p95_line).sum()),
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
