# scripts/cost_model.py
# Role: assign replacement costs to network assets and write augmented parquets
# Author: Dennies Bor
# Description: snaps voltage to standard classes, applies unit-cost tables,
#              writes data/hotspots/{subs,lines}_cost.parquet.
#              Downstream scripts join on SS_ID and line name to get
#              replacement_cost_usd and asset_class.

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from configs import HOTSPOTS_DIR, NETWORK_DIR, get_logger
from utils import (
    ArtifactSet,
    atomic_write_parquet,
    load_lines,
    load_subs,
)

log = get_logger("cost_model")

KM_PER_MILE = 1.60934

LINE_COST_PER_MILE = {
    69:  1_500_000,
    115: 2_500_000,
    161: 2_750_000,
    230: 3_000_000,
    345: 3_050_000,
    500: 3_600_000,
    765: 5_900_000,
}
SUB_COST = {
    69:  8_000_000,
    115: 15_000_000,
    161: 20_000_000,
    230: 37_500_000,
    345: 75_000_000,
    500: 150_000_000,
    765: 300_000_000,
}

VOLT_KEYS = np.array(sorted(LINE_COST_PER_MILE.keys()))

SUBS_OUT  = HOTSPOTS_DIR / "subs_cost.parquet"
LINES_OUT = HOTSPOTS_DIR / "lines_cost.parquet"


def _output_paths(output_dir: Path | None) -> tuple[Path, Path]:
    if output_dir is None:
        return SUBS_OUT, LINES_OUT
    return output_dir / SUBS_OUT.name, output_dir / LINES_OUT.name


def _artifacts(output_dir: Path | None = None) -> ArtifactSet:
    return ArtifactSet.for_module(
        __file__,
        outputs=_output_paths(output_dir),
        dependencies=(NETWORK_DIR,),
    )


def snap_voltage(v_kv: float) -> int:
    return int(VOLT_KEYS[np.argmin(np.abs(VOLT_KEYS - v_kv))])


def main(*, force: bool = False, output_dir: Path | None = None) -> int:
    subs_out, lines_out = _output_paths(output_dir)
    artifacts = _artifacts(output_dir)
    if not force and artifacts.is_current():
        log.info("outputs current from dependency manifest")
        return 0

    subs  = load_subs()
    lines = load_lines()

    # lines -- length column already in km from preprocess
    lines["volt_snap"] = lines["V"].apply(snap_voltage)
    lines["cost_per_km"] = lines["volt_snap"].map(LINE_COST_PER_MILE) / KM_PER_MILE
    lines["replacement_cost_usd"] = lines["cost_per_km"] * lines["length"]

    # subs
    subs["max_line_volt_kv"] = subs["LINE_VOLTS"].apply(lambda x: max(x))
    subs["volt_snap"] = subs["max_line_volt_kv"].apply(snap_voltage)
    subs["replacement_cost_usd"] = subs["volt_snap"].map(SUB_COST)
    subs["asset_class"] = subs["volt_snap"].apply(
        lambda v: "sub_lv" if v <= 161 else ("sub_mv" if v <= 345 else "sub_hv")
    )

    atomic_write_parquet(subs, subs_out)
    atomic_write_parquet(lines, lines_out)
    artifacts.write_manifest()

    log.info(
        "lines: %d | $%.2fB",
        len(lines),
        lines["replacement_cost_usd"].sum() / 1e9,
    )
    log.info(
        "subs:  %d | $%.2fB",
        len(subs),
        subs["replacement_cost_usd"].sum() / 1e9,
    )
    log.info(
        "total: $%.2fB",
        (lines["replacement_cost_usd"].sum() + subs["replacement_cost_usd"].sum()) / 1e9,
    )
    log.info("wrote %s, %s", subs_out, lines_out)
    return 0


def cli() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--output-dir", type=Path)
    a = ap.parse_args()
    sys.exit(main(force=a.force, output_dir=a.output_dir))


if __name__ == "__main__":
    cli()
