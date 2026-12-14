# scripts/hazard_wildfire.py
# Role: compute wildfire hazard exposure on the preprocessed power network
# Author: Dennies Bor
# Description: samples USFS WHP 2023 continuous and class rasters at subs and nodes,
#              masks non-burnable classes, aggregates to lines, and writes hotspots.

from __future__ import annotations

import argparse
import sys

import rasterio

from configs import HAZARDS_DIR, HOTSPOTS_DIR, NETWORK_DIR, get_logger
from utils import (
    ArtifactSet,
    atomic_write_parquet,
    aggregate_to_lines,
    load_lines,
    load_nodes,
    load_subs,
    load_wildfire_rasters,
    sample_raster_at_points,
)

log = get_logger("hazard_wildfire")

SUBS_OUT = HOTSPOTS_DIR / "subs_wildfire.parquet"
LINES_OUT = HOTSPOTS_DIR / "lines_wildfire.parquet"


def _artifacts() -> ArtifactSet:
    return ArtifactSet.for_module(
        __file__,
        outputs=(SUBS_OUT, LINES_OUT),
        dependencies=(NETWORK_DIR, HAZARDS_DIR / "wildfire"),
    )


def _raster_meta(path, default_nodata):
    """Return raster CRS and nodata value."""
    with rasterio.open(path) as src:
        nodata = src.nodata if src.nodata is not None else default_nodata
        return src.crs, nodata


def main(*, force: bool = False) -> int:
    artifacts = _artifacts()
    if not force and artifacts.is_current():
        log.info("outputs current from dependency manifest")
        return 0

    whp_cnt_raster, whp_cls_raster = load_wildfire_rasters()

    whp_cnt_crs, whp_cnt_nodata = _raster_meta(whp_cnt_raster, 2147483647)
    whp_cls_crs, whp_cls_nodata = _raster_meta(whp_cls_raster, 255)

    if whp_cnt_crs != whp_cls_crs:
        raise ValueError(
            f"wildfire raster CRS mismatch: {whp_cnt_crs} vs {whp_cls_crs}"
        )

    subs = load_subs().to_crs(whp_cnt_crs)
    nodes = load_nodes().to_crs(whp_cnt_crs)
    lines = load_lines()

    subs_wf = sample_raster_at_points(
        subs,
        whp_cnt_raster,
        "whp_cnt",
        nodata=whp_cnt_nodata,
    )
    subs_wf = sample_raster_at_points(
        subs_wf.to_crs(whp_cls_crs),
        whp_cls_raster,
        "whp_cls",
        nodata=whp_cls_nodata,
    )

    nodes_wf = sample_raster_at_points(
        nodes,
        whp_cnt_raster,
        "whp_cnt",
        nodata=whp_cnt_nodata,
    )
    nodes_wf = sample_raster_at_points(
        nodes_wf.to_crs(whp_cls_crs),
        whp_cls_raster,
        "whp_cls",
        nodata=whp_cls_nodata,
    )

    # classes >=6 are non-burnable / masked in the notebook workflow
    subs_wf.loc[subs_wf["whp_cls"] >= 6, ["whp_cnt", "whp_cls"]] = float("nan")
    nodes_wf.loc[nodes_wf["whp_cls"] >= 6, ["whp_cnt", "whp_cls"]] = float("nan")

    line_agg = aggregate_to_lines(nodes_wf, "whp_cnt", prefix="whp")
    lines_wf = lines.copy()
    lines_wf["line_id"] = lines_wf.index.astype(int)
    lines_wf = lines_wf.join(line_agg, on="line_id")

    HOTSPOTS_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(subs_wf, SUBS_OUT)
    atomic_write_parquet(lines_wf, LINES_OUT)
    artifacts.write_manifest()

    p95_sub = subs_wf["whp_cnt"].quantile(0.95)
    p95_line = lines_wf["whp_p95"].quantile(0.95)

    log.info(
        "WHP range (subs): %.0f - %.0f",
        subs_wf["whp_cnt"].min(),
        subs_wf["whp_cnt"].max(),
    )
    log.info(
        "sub hotspots: %d (>=%.0f); line hotspots: %d (>=%.0f)",
        int((subs_wf["whp_cnt"] >= p95_sub).sum()),
        p95_sub,
        int((lines_wf["whp_p95"] >= p95_line).sum()),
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
