# scripts/hazard_geomag.py
# Role: integrate Oughton et al. 2025 (C-SWIM) geomagnetic storm failure
#       probabilities into the multi-hazard pipeline.
# Author: Dennies Bor
# Source: Oughton, E. J., et al. (2025). Major geomagnetic storms and the
#         US high-voltage transmission network.
# Description: aggregates 2039 Monte Carlo realizations of per-substation
#              failure probability to a mean for every substation that has any
#              non-zero exposure.  All exposed substations are written to
#              affected_subs_geomag_{rp}yr.parquet; mean_failure_prob is used
#              as a probability weight in the downstream fragility and econ
#              models rather than applying a binary failure threshold.

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from configs import GEOMAG_RP_DIR, HOTSPOTS_DIR, NETWORK_DIR, get_logger
from utils import ArtifactSet, atomic_write_parquet, load_subs

log = get_logger("hazard_geomag")


def _output_path(rp: int) -> Path:
    return HOTSPOTS_DIR / f"affected_subs_geomag_{rp}yr.parquet"


def _artifacts(rp: int) -> ArtifactSet:
    return ArtifactSet.for_module(
        __file__,
        outputs=(_output_path(rp),),
        dependencies=(NETWORK_DIR, GEOMAG_RP_DIR[rp]),
        parameters={"return_period": rp},
        variant=f"{rp}yr",
    )


def _load_cswim_failures(rp: int) -> pd.DataFrame:
    src = GEOMAG_RP_DIR[rp]
    if not src.exists():
        raise FileNotFoundError(f"{src} missing")

    parts = sorted(src.glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError(f"no part-*.parquet files in {src}")

    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    log.info("rp=%d: loaded %d rows from %d part files", rp, len(df), len(parts))
    return df


def _aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """Return per-substation mean failure probability across all MC realisations."""
    stats = (
        df.groupby("sub_id")["failure_prob"]
        .mean()
        .reset_index()
        .rename(columns={"sub_id": "SS_ID", "failure_prob": "mean_failure_prob"})
    )
    stats["SS_ID"] = stats["SS_ID"].astype(str)
    return stats


def main(*, rp: int = 100, force: bool = False) -> int:
    if rp not in GEOMAG_RP_DIR:
        raise ValueError(f"rp must be one of {list(GEOMAG_RP_DIR)}")

    out_path = _output_path(rp)
    artifacts = _artifacts(rp)
    if not force and artifacts.is_current():
        log.info("output current from dependency manifest")
        return 0

    df = _load_cswim_failures(rp)
    stats = _aggregate(df)
    exposed = stats[stats["mean_failure_prob"] > 0].copy()
    exposed["failure_mode"] = "direct"

    subs = load_subs()
    subs["SS_ID"] = subs["SS_ID"].astype(str)
    affected = subs.merge(
        exposed[["SS_ID", "failure_mode", "mean_failure_prob"]],
        on="SS_ID", how="inner",
    )

    HOTSPOTS_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(affected, out_path)
    artifacts.write_manifest()

    log.info(
        "rp=%d: %d substations exposed  (mean_failure_prob mean=%.4f, max=%.4f)",
        rp, len(affected),
        affected["mean_failure_prob"].mean(), affected["mean_failure_prob"].max(),
    )
    log.info("wrote %s", out_path.name)
    return 0


def cli() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rp", type=int, default=100, choices=[100, 250])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    sys.exit(main(rp=a.rp, force=a.force))


if __name__ == "__main__":
    cli()
