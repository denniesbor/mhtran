# scripts/econ.py
# Role: Leontief input-output economic impact model for power grid disruptions
# Author: Dennies Bor
# Description: loads the 10-sector IO tables and substation service-area GDP
#              tiles, merges with per-hazard affected-substation parquets from
#              scripts/fragility.py, computes a population-share final-demand
#              shock (rho * F_consumption / 365) and propagates it through the
#              Leontief inverse: delta_x = L @ delta_f.  Writes
#              data/hotspots/{io_scalars,io_sector}.parquet.
#              Requires scripts/fragility.py to have run first.

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pickle

import geopandas as gpd
import numpy as np
import pandas as pd
from numpy.linalg import solve

from configs import CSWIM_ECON_PKL, HOTSPOTS_DIR, IO_DIR, TILES_DIR, get_logger

log = get_logger("econ")

SCALARS_OUT = HOTSPOTS_DIR / "io_scalars.parquet"
SECTOR_OUT  = HOTSPOTS_DIR / "io_sector.parquet"

GDP_TO_SECTOR = {
    "GDP_AGR":          "AGR",
    "GDP_MINING":       "MINING",
    "GDP_UTIL_CONST":   "UTIL_CONST",
    "GDP_MANUF":        "MANUF",
    "GDP_TRADE_TRANSP": "TRADE_TRANSP",
    "GDP_INFO":         "INFO",
    "GDP_FIRE":         "FIRE",
    "GDP_PROF_OTHER":   "PROF_OTHER",
    "GDP_EDUC_ENT":     "EDUC_ENT",
    "GDP_G":            "G",
}

HAZARD_SCENARIOS = {
    "earthquake": "475yr return period (10% in 50yr)",
    "flood":      "100yr return period (1% annual)",
    "landslide":  "susceptibility index (USGS)",
    "wildfire":   "WHP index (USDA 2023)",
    "lightning":  "annual flash rate (NASA LIS/OTD)",
    "wind":       "100yr return period (1% annual)",
    "hail":       "historical annual rate 1955-2024",
    "tornado":    "historical annual rate 1996-2024",
    "fzg":        "SPIA index 50-yr RP (Coburn et al. 2024)",
    "geomag":     "100-yr RP (Oughton et al. 2025)",
    "geomag_250yr": "250-yr RP (Oughton et al. 2025)",
}


def _build_leontief(io_dir: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Return (sectors, L, f_consumption).

    L = (I-A)^-1  — Leontief inverse.
    f_consumption = F010 + F100  — annual household + government final demand ($M).
    """
    A_df  = pd.read_csv(io_dir / "direct_requirements.csv", index_col=0)
    fd_df = pd.read_csv(io_dir / "final_demand.csv",         index_col=0)

    sectors = A_df.index.tolist()
    A = A_df.to_numpy(float)
    n = len(sectors)
    L = solve(np.eye(n) - A, np.eye(n))

    fd_df = fd_df.reindex(sectors)
    f_consumption = fd_df["F010"].to_numpy(float) + fd_df["F100"].to_numpy(float)

    log.info("IO model: %d sectors, Leontief inverse built", n)
    return sectors, L, f_consumption


def _load_sub_econ(tiles_dir: Path) -> gpd.GeoDataFrame:
    tiles = sorted(tiles_dir.glob("tile_*.gpkg"))
    if not tiles:
        raise FileNotFoundError(f"no tile_*.gpkg found under {tiles_dir}")

    dfs = []
    for t in tiles:
        try:
            dfs.append(gpd.read_file(t))
        except Exception as e:
            log.warning("skipped %s: %s", t.name, e)

    merged = gpd.GeoDataFrame(pd.concat(dfs, ignore_index=True), crs=dfs[0].crs)
    id_col = "sub_id" if "sub_id" in merged.columns else "name"

    gdp_cols = sorted(c for c in merged.columns if c.startswith("GDP_"))
    est_cols = sorted(c for c in merged.columns if c.startswith("EST_"))
    pop_col  = ["POP20"] if "POP20" in merged.columns else []
    econ_cols = gdp_cols + est_cols + pop_col

    # sum across tiles per sub_id (service areas can span tile boundaries)
    sub_econ = (
        merged.sort_values(id_col)
        .groupby(id_col, as_index=False)
        .agg({**{c: "sum" for c in econ_cols}, "geometry": "first"})
    )
    sub_econ = gpd.GeoDataFrame(sub_econ, geometry="geometry", crs=merged.crs)
    sub_econ["sub_id"] = sub_econ[id_col].astype(str)

    # rescale to ZCTA national totals to correct for dasymetric mass loss
    if CSWIM_ECON_PKL.exists():
        with open(CSWIM_ECON_PKL, "rb") as f:
            _, _, _, zcta_gdf, _ = pickle.load(f)
        for c in econ_cols:
            if c not in zcta_gdf.columns:
                continue
            target   = float(zcta_gdf[c].sum())
            observed = float(sub_econ[c].sum())
            if observed > 0 and target > 0:
                sub_econ[c] *= target / observed
        log.info("tile aggregates rescaled to ZCTA national totals")
    else:
        log.warning("CSWIM_ECON_PKL not found -- skipping rescaling")

    log.info("sub_econ: %d substations from %d tiles", len(sub_econ), len(tiles))
    return sub_econ


def _run_hazard_io(
    hazard: str,
    scenario: str,
    affected: gpd.GeoDataFrame,
    sub_econ: gpd.GeoDataFrame,
    sectors: list[str],
    L: np.ndarray,
    f_consumption: np.ndarray,
    pop_total: float,
) -> dict:
    zero = pd.Series(0.0, index=sectors)
    if len(affected) == 0 or pop_total <= 0:
        return {
            "scenario":      scenario,
            "n_affected":    0,
            "pop_affected":  0.0,
            "delta_f":       zero,
            "delta_x":       zero,
            "direct_loss":   0.0,
            "total_loss":    0.0,
            "multiplier":    0.0,
            "failure_modes": {},
        }

    affected = affected.copy()
    affected["SS_ID"] = affected["SS_ID"].astype(str)
    affected_e = affected.merge(
        sub_econ[["sub_id", "POP20"]],
        left_on="SS_ID", right_on="sub_id", how="left",
    )

    # geomag: weight population by mean_failure_prob (expected P(failure) per sub)
    if "mean_failure_prob" in affected_e.columns:
        pop_affected = (affected_e["mean_failure_prob"] * affected_e["POP20"]).sum()
    else:
        pop_affected = affected_e["POP20"].sum()
    rho = pop_affected / pop_total

    # daily final-demand shock: population share of household + government consumption
    delta_f_arr = -(1.0 / 365.0) * rho * f_consumption
    delta_x_arr = L @ delta_f_arr

    delta_f = pd.Series(-delta_f_arr, index=sectors)   # sign flip → positive loss
    delta_x = pd.Series(-delta_x_arr, index=sectors)

    direct_loss = float(delta_f.sum())
    total_loss  = float(delta_x.sum())

    log.info(
        "%s | affected %d  pop %.2fM  rho %.4f  direct $%.1fM  total $%.1fM  mult %.2fx",
        hazard, len(affected), pop_affected / 1e6, rho,
        direct_loss, total_loss,
        total_loss / direct_loss if direct_loss > 0 else 0,
    )

    return {
        "scenario":      scenario,
        "n_affected":    len(affected),
        "pop_affected":  pop_affected,
        "delta_f":       delta_f,
        "delta_x":       delta_x,
        "direct_loss":   direct_loss,
        "total_loss":    total_loss,
        "multiplier":    total_loss / direct_loss if direct_loss > 0 else 0.0,
        "failure_modes": affected["failure_mode"].value_counts().to_dict(),
    }


def main(*, force: bool = False) -> int:
    if not force and SCALARS_OUT.exists() and SECTOR_OUT.exists():
        log.info("outputs exist; use --force to recompute")
        return 0

    for p in (IO_DIR, TILES_DIR):
        if not p.exists():
            raise FileNotFoundError(f"{p} missing")

    sectors, L, f_consumption = _build_leontief(IO_DIR)
    sub_econ  = _load_sub_econ(TILES_DIR)
    pop_total = float(sub_econ["POP20"].sum())
    log.info("grid-served population total: %.2fM", pop_total / 1e6)

    results: dict[str, dict] = {}
    for hazard, scenario in HAZARD_SCENARIOS.items():
        stem = "geomag_100yr" if hazard == "geomag" else hazard
        aff_path = HOTSPOTS_DIR / f"affected_subs_{stem}.parquet"
        if not aff_path.exists():
            log.warning("%s missing -- run scripts/fragility.py first", aff_path.name)
            continue
        affected = gpd.read_parquet(aff_path)
        results[hazard] = _run_hazard_io(
            hazard, scenario, affected, sub_econ,
            sectors, L, f_consumption, pop_total,
        )

    if not results:
        log.error("no hazard results found; nothing written")
        return 1

    # scalars: one row per hazard
    scalars = pd.DataFrame([
        {
            "hazard":       h,
            "scenario":     r["scenario"],
            "n_affected":   r["n_affected"],
            "pop_affected": r["pop_affected"],
            "direct_loss":  r["direct_loss"],
            "total_loss":   r["total_loss"],
            "multiplier":   r["multiplier"],
            **{f"fm_{k}": v for k, v in r["failure_modes"].items()},
        }
        for h, r in results.items()
    ])

    # sector impacts: long format (hazard, sector, direct, total)
    sector_rows = []
    for h, r in results.items():
        for sec in sectors:
            sector_rows.append({
                "hazard":  h,
                "sector":  sec,
                "direct":  r["delta_f"].get(sec, 0.0),
                "total":   r["delta_x"].get(sec, 0.0),
            })
    sector_df = pd.DataFrame(sector_rows)

    HOTSPOTS_DIR.mkdir(parents=True, exist_ok=True)
    scalars.to_parquet(SCALARS_OUT)
    sector_df.to_parquet(SECTOR_OUT)

    log.info("  %-12s %-35s %5s %7s %13s %12s %5s",
             "Hazard", "Scenario", "Subs", "Pop(M)", "Direct($M/d)", "Total($M/d)", "Mult")
    for h, r in results.items():
        log.info("  %-12s %-35s %5d %7.2f %13.1f %12.1f %5.2fx",
                 h, r["scenario"], r["n_affected"],
                 r["pop_affected"] / 1e6, r["direct_loss"],
                 r["total_loss"], r["multiplier"])

    log.info("wrote %s, %s", SCALARS_OUT.name, SECTOR_OUT.name)
    return 0


def cli() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    sys.exit(main(force=ap.parse_args().force))


if __name__ == "__main__":
    cli()
