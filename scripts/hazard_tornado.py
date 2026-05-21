# scripts/hazard_tornado.py
# Role: compute tornado exposure on the preprocessed power network
# Author: Dennies Bor
# Description: buffers SPC tornado tracks, spatial-joins them to subs and nodes,
#              aggregates EF2+ annual hit rates to lines, and writes hotspots.

from __future__ import annotations

import argparse
import sys

import geopandas as gpd
import numpy as np
import pandas as pd

from configs import HOTSPOTS_DIR, get_logger
from utils import load_lines, load_nodes, load_subs, load_tornado_tracks

log = get_logger("hazard_tornado")

SUBS_OUT = HOTSPOTS_DIR / "subs_tornado.parquet"
LINES_OUT = HOTSPOTS_DIR / "lines_tornado.parquet"

METRIC_CRS = "EPSG:5070"


def _clean_tracks(torn_raw: gpd.GeoDataFrame, *, start_year: int) -> gpd.GeoDataFrame:
    """Keep known-magnitude tracks from start_year onward and buffer by width."""
    torn = torn_raw.copy()

    for col in ("mag", "yr", "wid"):
        if col not in torn.columns:
            raise ValueError(f"tornado tracks missing column: {col}")
        torn[col] = pd.to_numeric(torn[col], errors="coerce")

    torn = torn[
        (torn["mag"] >= 0)
        & (torn["yr"] >= start_year)
        & torn.geometry.notna()
        & ~torn.geometry.is_empty
    ].copy()

    if len(torn) == 0:
        raise ValueError(
            f"no tornado tracks left after filtering to yr >= {start_year}"
        )

    torn = torn.to_crs(METRIC_CRS)
    torn["buf_m"] = np.maximum(torn["wid"].fillna(0) * 0.9144, 50.0)
    torn["geometry"] = torn.buffer(torn["buf_m"])

    return torn


def _hit_agg(joined: gpd.GeoDataFrame, *, n_years: int, by_line: bool) -> pd.DataFrame:
    """Aggregate tornado intersections into annual hit-rate columns."""
    hits = joined[joined["mag"].notna()].copy()
    if len(hits) == 0:
        return pd.DataFrame()

    group_key = "line_id" if by_line else hits.index
    out = hits.groupby(group_key).agg(
        total_hits=("mag", "size"),
        ef2plus_hits=("mag", lambda x: int((x >= 2).sum())),
        max_mag=("mag", "max"),
        n_unique_years=("yr", lambda x: x.nunique()),
    )
    out["annual_hit_rate"] = out["total_hits"] / n_years
    out["annual_ef2plus_rate"] = out["ef2plus_hits"] / n_years
    return out


def main(*, start_year: int = 1996, force: bool = False) -> int:
    if not force and SUBS_OUT.exists() and LINES_OUT.exists():
        log.info("outputs exist; use --force to recompute")
        return 0

    torn = _clean_tracks(load_tornado_tracks(), start_year=start_year)
    n_years = int(torn["yr"].nunique())

    nodes = load_nodes().to_crs(METRIC_CRS)
    subs = load_subs().to_crs(METRIC_CRS)
    lines = load_lines()

    nodes_torn = gpd.sjoin(
        nodes[["line_id", "geometry"]],
        torn[["mag", "yr", "geometry"]],
        how="left",
        predicate="intersects",
    )
    subs_join = gpd.sjoin(
        subs,
        torn[["mag", "yr", "geometry"]],
        how="left",
        predicate="intersects",
    )

    node_hits = _hit_agg(nodes_torn, n_years=n_years, by_line=True)
    sub_hits = _hit_agg(subs_join, n_years=n_years, by_line=False)

    lines_torn = lines.copy()
    lines_torn["line_id"] = lines_torn.index.astype(int)
    lines_torn = lines_torn.join(node_hits, on="line_id")

    subs_torn = subs.join(sub_hits)

    HOTSPOTS_DIR.mkdir(parents=True, exist_ok=True)
    subs_torn.to_parquet(SUBS_OUT)
    lines_torn.to_parquet(LINES_OUT)

    lines_ok = lines_torn.dropna(subset=["annual_ef2plus_rate"])
    subs_ok = subs_torn.dropna(subset=["annual_ef2plus_rate"])

    p95_line = lines_ok["annual_ef2plus_rate"].quantile(0.95)
    p95_sub = subs_ok["annual_ef2plus_rate"].quantile(0.95)

    log.info(
        "tornado tracks %d-%d: %d tracks, %d years",
        start_year,
        int(torn["yr"].max()),
        len(torn),
        n_years,
    )
    log.info(
        "line hotspots: %d (>=%.4f EF2+/yr); sub hotspots: %d (>=%.4f EF2+/yr)",
        int((lines_ok["annual_ef2plus_rate"] >= p95_line).sum()),
        p95_line,
        int((subs_ok["annual_ef2plus_rate"] >= p95_sub).sum()),
        p95_sub,
    )
    log.info("wrote %s, %s", SUBS_OUT.name, LINES_OUT.name)
    return 0


def cli() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-year", type=int, default=1996)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    sys.exit(main(start_year=a.start_year, force=a.force))
    

if __name__ == "__main__":
    cli()   
