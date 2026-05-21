# scripts/hazard_seismic.py
# Role: compute seismic PGA exposure on the preprocessed power network
# Author: Dennies Bor
# Description: assigns nearest USGS NSHM 475-year PGA to subs and nodes, aggregates
#              node PGA to lines, and writes augmented gdfs to data/hotspots/.

from __future__ import annotations

import argparse
import sys

import numpy as np

from configs import HOTSPOTS_DIR, get_logger
from utils import (
    aggregate_to_lines,
    load_lines,
    load_nodes,
    load_seismic_pga_map,
    load_subs,
    nearest_value_from_points,
)

log = get_logger("hazard_seismic")

SUBS_OUT = HOTSPOTS_DIR / "subs_seismic.parquet"
LINES_OUT = HOTSPOTS_DIR / "lines_seismic.parquet"


def main(*, force: bool = False) -> int:
    if not force and SUBS_OUT.exists() and LINES_OUT.exists():
        log.info("outputs exist; use --force to recompute")
        return 0

    nodes = load_nodes()
    subs = load_subs().to_crs(nodes.crs)
    lines = load_lines()

    pga = load_seismic_pga_map().to_crs(nodes.crs)

    subs_seis = nearest_value_from_points(subs, pga, "475", "pga_475")
    nodes_seis = nearest_value_from_points(nodes, pga, "475", "pga_475")

    line_pga = aggregate_to_lines(nodes_seis, "pga_475", prefix="sa")
    lines_seis = lines.copy()
    lines_seis["line_id"] = lines_seis.index.astype(int)
    lines_seis = lines_seis.join(line_pga, on="line_id")

    HOTSPOTS_DIR.mkdir(parents=True, exist_ok=True)
    subs_seis.to_parquet(SUBS_OUT)
    lines_seis.to_parquet(LINES_OUT)

    p95_sub = subs_seis["pga_475"].quantile(0.95)
    p95_line = lines_seis["sa_p95"].quantile(0.95)

    log.info(
        "PGA range: %.4f - %.4f g",
        subs_seis["pga_475"].min(),
        subs_seis["pga_475"].max(),
    )
    log.info(
        "sub hotspots: %d (>=%.4fg); line hotspots: %d (>=%.4fg)",
        int((subs_seis["pga_475"] >= p95_sub).sum()),
        p95_sub,
        int((lines_seis["sa_p95"] >= p95_line).sum()),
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
