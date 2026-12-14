# scripts/hazard_fzg.py
# Role: compute freezing rain + wind gust (FZG) exposure on the preprocessed power network
# Author: Dennies Bor
# Description: joins state-level 50-yr return period ice accumulation, concurrent gust, and
#              SPIA index from Coburn et al. (2024) to subs and nodes via state polygon
#              intersection; aggregates node values to lines; writes augmented gdfs to
#              data/hotspots/. Viz is in viz/fzg_hazard.py.
#
# Source: Coburn, J., Barthelmie, R. J., & Pryor, S. C. (2024). Quantifying the compound
#         hazard of freezing rain and wind gusts across CONUS. Environmental Research
#         Letters, 19(4), 044016. https://doi.org/10.1088/1748-9326/ad30a4
# Data:   https://zenodo.org/records/10080809

from __future__ import annotations

import argparse
import sys

import geopandas as gpd
import numpy as np
import pandas as pd

from configs import (
    FREEZING_RAIN_DIR,
    HOTSPOTS_DIR,
    NAME_TO_USPS,
    NETWORK_DIR,
    US_GEO_DIR,
    get_logger,
)
from utils import (
    ArtifactSet,
    atomic_write_parquet,
    load_fzg_atlas,
    load_lines,
    load_nodes,
    load_states,
    load_subs,
)

log = get_logger("hazard_fzg")

SUBS_OUT = HOTSPOTS_DIR / "subs_fzg.parquet"
LINES_OUT = HOTSPOTS_DIR / "lines_fzg.parquet"


def _artifacts() -> ArtifactSet:
    return ArtifactSet.for_module(
        __file__,
        outputs=(SUBS_OUT, LINES_OUT),
        dependencies=(NETWORK_DIR, FREEZING_RAIN_DIR, US_GEO_DIR),
    )


def load_state_hazard() -> gpd.GeoDataFrame:
    """Load state polygons joined with 50-yr R_eq, G, and SPI from Coburn et al. (2024)."""
    fz_states = load_fzg_atlas(sheet_name="State_Summary")
    fz_states["STATE"] = fz_states["STATE"].astype(str).str.strip("'").str.strip()
    fz_states["STUSPS"] = fz_states["STATE"].map(NAME_TO_USPS)

    for c in ("R_50RP", "G_50RP", "SPI_50RP"):
        fz_states[c] = pd.to_numeric(fz_states[c], errors="coerce")

    states = load_states()
    states_fz = states.merge(
        fz_states[["STUSPS", "R_50RP", "G_50RP", "SPI_50RP"]],
        on="STUSPS", how="left",
    )
    return states_fz[["STUSPS", "R_50RP", "G_50RP", "SPI_50RP", "geometry"]]


def main(*, force: bool = False) -> int:
    artifacts = _artifacts()
    if not force and artifacts.is_current():
        log.info("outputs current from dependency manifest")
        return 0

    states_fz = load_state_hazard()

    subs = load_subs().to_crs(states_fz.crs)
    nodes = load_nodes().to_crs(states_fz.crs)
    lines = load_lines()

    # polygon-within join (subs and nodes inherit their state's 50-yr values)
    subs_fzg = gpd.sjoin(
        subs, states_fz, how="left", predicate="within"
    ).drop(columns="index_right", errors="ignore")

    nodes_fzg = gpd.sjoin(
        nodes, states_fz, how="left", predicate="within"
    ).drop(columns="index_right", errors="ignore")

    # aggregate node-level R_50, G_50, SPI_50 to parent lines
    line_fzg = (
        nodes_fzg.dropna(subset=["R_50RP"])
        .groupby("line_id")
        .agg(
            req_mean=("R_50RP", "mean"),
            req_max=("R_50RP", "max"),
            req_p95=("R_50RP", lambda x: np.nanpercentile(x, 95)),
            gust_mean=("G_50RP", "mean"),
            gust_max=("G_50RP", "max"),
            gust_p95=("G_50RP", lambda x: np.nanpercentile(x, 95)),
            spi_max=("SPI_50RP", "max"),
        )
    )

    lines_fzg = lines.copy()
    lines_fzg["line_id"] = lines_fzg.index.astype(int)
    lines_fzg = lines_fzg.join(line_fzg, on="line_id")

    HOTSPOTS_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(subs_fzg, SUBS_OUT)
    atomic_write_parquet(lines_fzg, LINES_OUT)
    artifacts.write_manifest()

    # summary (categorical SPI thresholds, not percentile-based, since SPI is discrete 0-5)
    sub_exp = int((subs_fzg["SPI_50RP"] >= 4).sum())
    sub_hot = int((subs_fzg["SPI_50RP"] >= 5).sum())
    line_exp = int((lines_fzg["spi_max"] >= 4).sum())
    line_hot = int((lines_fzg["spi_max"] >= 5).sum())

    log.info(
        "R_eq range (subs): %.2f - %.2f cm; G range: %.1f - %.1f m/s",
        subs_fzg["R_50RP"].min(),
        subs_fzg["R_50RP"].max(),
        subs_fzg["G_50RP"].min(),
        subs_fzg["G_50RP"].max(),
    )
    log.info(
        "sub exposure (SPI>=4): %d; sub hotspots (SPI=5): %d",
        sub_exp,
        sub_hot,
    )
    log.info(
        "line exposure (SPI>=4): %d; line hotspots (SPI=5): %d",
        line_exp,
        line_hot,
    )
    log.info("wrote %s, %s", SUBS_OUT.name, LINES_OUT.name)
    return 0


def cli() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    sys.exit(main(force=ap.parse_args().force))


if __name__ == "__main__":
    cli()
