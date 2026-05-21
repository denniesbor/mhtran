# scripts/cost_model.py
# Role: assign replacement costs to network assets and write augmented parquets
# Author: Dennies Bor
# Description: snaps voltage to standard classes, applies unit-cost tables,
#              writes data/hotspots/{subs,lines}_cost.parquet.
#              Downstream scripts join on SS_ID / line index to get
#              replacement_cost_usd and asset_class.

from __future__ import annotations

import argparse
import sys

import numpy as np

from configs import HOTSPOTS_DIR, get_logger
from utils import load_lines, load_subs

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


def snap_voltage(v_kv: float) -> int:
    return int(VOLT_KEYS[np.argmin(np.abs(VOLT_KEYS - v_kv))])


def main(*, force: bool = False) -> int:
    if not force and SUBS_OUT.exists() and LINES_OUT.exists():
        log.info("outputs exist; use --force to recompute")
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

    HOTSPOTS_DIR.mkdir(parents=True, exist_ok=True)
    subs.to_parquet(SUBS_OUT)
    lines.to_parquet(LINES_OUT)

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
    log.info("wrote %s, %s", SUBS_OUT.name, LINES_OUT.name)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    sys.exit(main(force=a.force))
