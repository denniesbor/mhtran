# scripts/fragility.py
# Role: apply fragility and cost models to produce per-asset EDR/EAL/EAD
# Author: Dennies Bor
# Description: loads hazard hotspot parquets and cost-model outputs, runs
#              expected-damage-ratio computation for each hazard, writes
#              data/hotspots/{subs,lines}_edr.parquet, per-hazard
#              affected_subs_{hazard}.parquet, and a scalar summary parquet.
#              Requires scripts/cost_model.py to have run first.

from __future__ import annotations

import argparse
import sys

import geopandas as gpd
import numpy as np
import pandas as pd

from configs import HOTSPOTS_DIR, get_logger
from utils import HAZARD_CONFIG, THRESHOLD, compute_edr, load_subs

log = get_logger("fragility")

N_MC = 10_000
CV   = 0.12

SUBS_OUT   = HOTSPOTS_DIR / "subs_edr.parquet"
LINES_OUT  = HOTSPOTS_DIR / "lines_edr.parquet"
SCALAR_OUT = HOTSPOTS_DIR / "edr_scalars.parquet"


def _build_sub_line_map(subs: gpd.GeoDataFrame) -> pd.DataFrame:
    return (
        subs[["SS_ID", "connected_tl_id"]]
        .explode("connected_tl_id")
        .rename(columns={"connected_tl_id": "line_name"})
        .dropna(subset=["line_name"])
        .assign(line_name=lambda x: x["line_name"].astype(str))
        .reset_index(drop=True)
    )


def get_subs_for_line(
    line_name: str, sub_line_map: pd.DataFrame, sub_df: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    ss_ids = sub_line_map[sub_line_map["line_name"] == str(line_name)]["SS_ID"].values
    return sub_df[sub_df["SS_ID"].isin(ss_ids)]


def get_affected_subs(
    failed_lines,
    failed_subs_ids,
    sub_line_map: pd.DataFrame,
    sub_df: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    indirect_ids  = set(
        sub_line_map[sub_line_map["line_name"].isin(failed_lines)]["SS_ID"].values
    )
    direct_ids    = set(failed_subs_ids)
    both_ids      = direct_ids & indirect_ids
    direct_only   = direct_ids - both_ids
    indirect_only = indirect_ids - both_ids

    affected = sub_df[sub_df["SS_ID"].isin(direct_ids | indirect_ids)].copy()
    affected["failure_mode"] = affected["SS_ID"].map(
        {
            **{i: "both"     for i in both_ids},
            **{i: "direct"   for i in direct_only},
            **{i: "indirect" for i in indirect_only},
        }
    )
    return affected


def _run_hazard(
    hazard: str,
    cfg: dict,
    subs_cost: gpd.GeoDataFrame,
    lines_cost: gpd.GeoDataFrame,
    sub_line_map: pd.DataFrame,
    sub_gdf: gpd.GeoDataFrame,
) -> dict:
    subs_raw  = gpd.read_parquet(HOTSPOTS_DIR / f"{cfg['subs_file']}.parquet")
    lines_raw = gpd.read_parquet(HOTSPOTS_DIR / f"{cfg['lines_file']}.parquet")
    transform = cfg["im_transform"]

    # subs: attach cost columns then compute EDR
    subs_out = (
        subs_raw
        .drop_duplicates(subset="SS_ID", keep="first")
        .drop(columns=["asset_class", "replacement_cost_usd", "volt_snap"], errors="ignore")
        .merge(
            subs_cost[["SS_ID", "asset_class", "volt_snap", "replacement_cost_usd"]],
            on="SS_ID", how="left",
        )
        .copy()
    )
    im_col = cfg["sub_im_col"]
    subs_out[f"im_{hazard}"] = subs_out[im_col].apply(
        lambda x: transform(x) if transform and pd.notna(x) else x
    )
    subs_out[f"edr_{hazard}"] = subs_out.apply(
        lambda r: compute_edr(r[f"im_{hazard}"], r["asset_class"], hazard), axis=1
    )
    if cfg["rate_col"] and cfg["rate_col"] in subs_raw.columns:
        rate = subs_raw.set_index("SS_ID")[cfg["rate_col"]].reindex(subs_out["SS_ID"]).values
        subs_out[f"eal_{hazard}"] = (
            subs_out[f"edr_{hazard}"] * subs_out["replacement_cost_usd"] * rate
        )
    else:
        subs_out[f"eal_{hazard}"] = (
            subs_out[f"edr_{hazard}"] * subs_out["replacement_cost_usd"]
        )
    subs_out[f"ead_{hazard}"] = subs_out[f"eal_{hazard}"] / 365

    # lines: index-join cost columns (same index as load_lines())
    lines_out = (
        lines_raw
        .drop_duplicates(subset="name", keep="first")
        .drop(columns=["replacement_cost_usd", "volt_snap"], errors="ignore")
        .join(lines_cost[["replacement_cost_usd", "volt_snap"]], how="left")
        .copy()
    )
    line_im_col = cfg["line_im_col"]
    if line_im_col in lines_out.columns:
        lines_out[f"im_{hazard}"] = lines_out[line_im_col].apply(
            lambda x: transform(x) if transform and pd.notna(x) else x
        )
        lines_out[f"edr_{hazard}"] = lines_out[f"im_{hazard}"].apply(
            lambda im: compute_edr(im, "line", hazard)
        )
        if cfg["rate_col"] and cfg["rate_col"] in lines_raw.columns:
            lines_out[f"eal_{hazard}"] = (
                lines_out[f"edr_{hazard}"] * lines_out["replacement_cost_usd"]
                * lines_raw[cfg["rate_col"]].values
            )
        else:
            lines_out[f"eal_{hazard}"] = (
                lines_out[f"edr_{hazard}"] * lines_out["replacement_cost_usd"]
            )
        lines_out[f"ead_{hazard}"] = lines_out[f"eal_{hazard}"] / 365
    else:
        lines_out[f"edr_{hazard}"] = 0.0
        lines_out[f"eal_{hazard}"] = 0.0
        lines_out[f"ead_{hazard}"] = 0.0

    sm_fail = subs_out[f"edr_{hazard}"] >= THRESHOLD
    sm_exp  = (subs_out[f"edr_{hazard}"] > 0) & ~sm_fail
    lm_fail = lines_out[f"edr_{hazard}"] >= THRESHOLD
    lm_exp  = (lines_out[f"edr_{hazard}"] > 0) & ~lm_fail

    sub_ead_pt  = subs_out[f"ead_{hazard}"].sum()
    line_ead_pt = lines_out[f"ead_{hazard}"].sum()
    rng = np.random.default_rng(42)
    total_ead_sigma = ((sub_ead_pt + line_ead_pt) * rng.normal(1.0, CV, N_MC)).std()

    failed_lines_arr = lines_out[lm_fail]["name"].astype(str).values
    failed_subs_arr  = subs_out[sm_fail]["SS_ID"].values
    affected = get_affected_subs(failed_lines_arr, failed_subs_arr, sub_line_map, sub_gdf)

    log.info(
        "%s | subs EAD $%.2fM  lines EAD $%.2fM  affected subs %d",
        hazard, sub_ead_pt / 1e6, line_ead_pt / 1e6, len(affected),
    )

    return {
        "subs":             subs_out,
        "lines":            lines_out,
        "affected_subs":    affected,
        "sub_eal":          subs_out[f"eal_{hazard}"].sum(),
        "line_eal":         lines_out[f"eal_{hazard}"].sum(),
        "sub_ead":          sub_ead_pt,
        "line_ead":         line_ead_pt,
        "sub_ead_failed":   subs_out[sm_fail][f"ead_{hazard}"].sum(),
        "sub_ead_exposed":  subs_out[sm_exp][f"ead_{hazard}"].sum(),
        "sub_ead_nominal":  subs_out[~sm_fail & ~sm_exp][f"ead_{hazard}"].sum(),
        "line_ead_failed":  lines_out[lm_fail][f"ead_{hazard}"].sum(),
        "line_ead_exposed": lines_out[lm_exp][f"ead_{hazard}"].sum(),
        "line_ead_nominal": lines_out[~lm_fail & ~lm_exp][f"ead_{hazard}"].sum(),
        "total_ead_sigma":  total_ead_sigma,
        "mean_edr_sub":     subs_out[f"edr_{hazard}"].mean(),
        "mean_edr_line":    lines_out[f"edr_{hazard}"].mean(),
    }


def _run_geomag(subs_cost: gpd.GeoDataFrame, rp: int = 100) -> dict:
    """Geomag special case: use mean_failure_prob as EDR, no line EAD."""
    aff_path = HOTSPOTS_DIR / f"affected_subs_geomag_{rp}yr.parquet"
    if not aff_path.exists():
        raise FileNotFoundError(
            f"{aff_path.name} missing -- run scripts/hazard_geomag.py --rp {rp} first"
        )

    aff = gpd.read_parquet(aff_path)
    aff["SS_ID"] = aff["SS_ID"].astype(str)

    merged = aff[["SS_ID", "mean_failure_prob", "failure_mode", "geometry"]].merge(
        subs_cost[["SS_ID", "replacement_cost_usd"]], on="SS_ID", how="left"
    )
    annual_rate = 1.0 / rp
    merged["ead_geomag"] = (
        merged["mean_failure_prob"] * merged["replacement_cost_usd"] * annual_rate / 365
    )

    sub_ead = merged["ead_geomag"].sum()
    sub_eal = sub_ead * 365
    rng = np.random.default_rng(42)
    total_ead_sigma = (sub_ead * rng.normal(1.0, CV, N_MC)).std()

    log.info(
        "geomag (rp=%d) | subs EAD $%.2fM  exposed subs %d",
        rp, sub_ead / 1e6, len(merged),
    )

    return {
        "subs":             merged,
        "lines":            None,
        "affected_subs":    aff,
        "sub_eal":          sub_eal,
        "line_eal":         0.0,
        "sub_ead":          sub_ead,
        "line_ead":         0.0,
        "sub_ead_failed":   sub_ead,
        "sub_ead_exposed":  0.0,
        "sub_ead_nominal":  0.0,
        "line_ead_failed":  0.0,
        "line_ead_exposed": 0.0,
        "line_ead_nominal": 0.0,
        "total_ead_sigma":  total_ead_sigma,
        "mean_edr_sub":     merged["mean_failure_prob"].mean(),
        "mean_edr_line":    0.0,
    }


def main(*, force: bool = False) -> int:
    if not force and SUBS_OUT.exists() and LINES_OUT.exists() and SCALAR_OUT.exists():
        log.info("outputs exist; use --force to recompute")
        return 0

    for p in (HOTSPOTS_DIR / "subs_cost.parquet", HOTSPOTS_DIR / "lines_cost.parquet"):
        if not p.exists():
            raise FileNotFoundError(f"{p.name} missing -- run scripts/cost_model.py first")

    subs_cost  = gpd.read_parquet(HOTSPOTS_DIR / "subs_cost.parquet")
    lines_cost = gpd.read_parquet(HOTSPOTS_DIR / "lines_cost.parquet")
    sub_gdf    = load_subs()
    sub_line_map = _build_sub_line_map(sub_gdf)
    log.info("sub-line map: %d pairs", len(sub_line_map))

    results: dict[str, dict] = {}
    for hazard, cfg in HAZARD_CONFIG.items():
        results[hazard] = _run_hazard(
            hazard, cfg, subs_cost, lines_cost, sub_line_map, sub_gdf
        )

    geomag_path = HOTSPOTS_DIR / "affected_subs_geomag_100yr.parquet"
    if geomag_path.exists():
        results["geomag"] = _run_geomag(subs_cost, rp=100)
    else:
        log.warning("affected_subs_geomag_100yr.parquet missing -- skipping geomag EAD")

    # wide subs parquet: cost columns + all hazard EDR columns
    subs_edr = subs_cost[["SS_ID", "asset_class", "volt_snap", "replacement_cost_usd", "geometry"]].copy()
    for hazard, r in results.items():
        if r["subs"] is None:
            continue
        edr_cols = [c for c in r["subs"].columns
                    if any(c.startswith(p) for p in ("edr_", "eal_", "ead_", "im_"))]
        subs_edr = subs_edr.merge(
            r["subs"][["SS_ID"] + edr_cols].drop_duplicates("SS_ID"),
            on="SS_ID", how="left",
        )

    # wide lines parquet: cost columns + all hazard EDR columns (index-joined)
    lines_edr = lines_cost[["name", "geometry", "volt_snap", "replacement_cost_usd"]].copy()
    for hazard, r in results.items():
        if r["lines"] is None:
            continue
        edr_cols = [c for c in r["lines"].columns
                    if any(c.startswith(p) for p in ("edr_", "eal_", "ead_", "im_"))]
        lines_edr = lines_edr.join(r["lines"][edr_cols], how="left")

    HOTSPOTS_DIR.mkdir(parents=True, exist_ok=True)
    subs_edr.to_parquet(SUBS_OUT)
    lines_edr.to_parquet(LINES_OUT)

    for hazard, r in results.items():
        aff = r["affected_subs"].copy()
        aff["hazard"] = hazard
        aff.to_parquet(HOTSPOTS_DIR / f"affected_subs_{hazard}.parquet")

    scalars = pd.DataFrame([
        {
            "hazard":           h,
            "sub_eal":          r["sub_eal"],
            "line_eal":         r["line_eal"],
            "sub_ead":          r["sub_ead"],
            "line_ead":         r["line_ead"],
            "sub_ead_failed":   r["sub_ead_failed"],
            "sub_ead_exposed":  r["sub_ead_exposed"],
            "line_ead_failed":  r["line_ead_failed"],
            "line_ead_exposed": r["line_ead_exposed"],
            "total_ead_sigma":  r["total_ead_sigma"],
            "mean_edr_sub":     r["mean_edr_sub"],
            "mean_edr_line":    r["mean_edr_line"],
        }
        for h, r in results.items()
    ])
    scalars.to_parquet(SCALAR_OUT)

    log.info("  %-15s %10s %14s %10s %8s %9s",
             "Hazard", "EAL ($B)", "EAD ($M/day)", "+-1sigma", "EDR_sub", "EDR_line")
    total_eal = total_ead = 0.0
    for h, r in results.items():
        eal = (r["sub_eal"] + r["line_eal"]) / 1e9
        ead = (r["sub_ead"] + r["line_ead"]) / 1e6
        total_eal += eal
        total_ead += ead
        log.info("  %-15s %10.3f %14.2f %10.2f %7.2f%% %8.2f%%",
                 h, eal, ead, r["total_ead_sigma"] / 1e6,
                 r["mean_edr_sub"] * 100, r["mean_edr_line"] * 100)
    log.info("  TOTAL          %10.3f %14.2f", total_eal, total_ead)
    log.info("wrote %s, %s, %s", SUBS_OUT.name, LINES_OUT.name, SCALAR_OUT.name)
    return 0


def cli() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    sys.exit(main(force=ap.parse_args().force))


if __name__ == "__main__":
    cli()
