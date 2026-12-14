# scripts/econ.py
# Role: Leontief model of economic impacts from power disruptions
# Author: Dennies Bor
# Description: loads input and output tables and economic service area tiles.
#              It requires C-SWIM socioeconomic totals, applies a population
#              share shock to daily final demand, and writes scenario economic
#              losses to data/hotspots/{io_scalars,io_sector}.parquet.
#              Requires scripts/fragility.py to have run first.

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from numpy.linalg import solve

from configs import CSWIM_ECON_PKL
from configs import HOTSPOTS_DIR
from configs import IO_DIR
from configs import NETWORK_DIR
from configs import TILES_DIR
from configs import get_logger
from utils import DAYS_PER_YEAR
from utils import HAZARD_REGISTRY
from utils import RISK_CONTRACT_VERSION
from utils import ArtifactSet
from utils import atomic_write_parquet
from utils import get_hazard_contract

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

def _output_paths(hotspots_dir: Path | None) -> tuple[Path, Path]:
    if hotspots_dir is None:
        return SCALARS_OUT, SECTOR_OUT
    return hotspots_dir / SCALARS_OUT.name, hotspots_dir / SECTOR_OUT.name


def _affected_input_paths(hotspots_dir: Path | None = None) -> tuple[Path, ...]:
    directory = HOTSPOTS_DIR if hotspots_dir is None else hotspots_dir
    return tuple(
        directory / f"affected_subs_{contract.affected_stem}.parquet"
        for contract in HAZARD_REGISTRY.values()
    )


def _artifacts(
    hotspots_dir: Path | None = None,
    *,
    population_file: Path | None = None,
    output_dir: Path | None = None,
    missing_population_policy: str = "error",
) -> ArtifactSet:
    allocation_inputs = (
        (TILES_DIR,) if population_file is None else
        (population_file, population_file.parent / "allocate_population.manifest.json", NETWORK_DIR / "subs.parquet")
    )
    return ArtifactSet.for_module(
        __file__,
        outputs=_output_paths(hotspots_dir if output_dir is None else output_dir),
        dependencies=(
            IO_DIR,
            *allocation_inputs,
            CSWIM_ECON_PKL,
            *_affected_input_paths(hotspots_dir),
        ),
        parameters={
            "days_per_year": DAYS_PER_YEAR,
            "economic_scaling": "required_cswim_zcta_national_totals",
            "zero_economic_column_policy": "preserve_only_when_source_and_tiles_are_zero",
            "risk_contract_version": RISK_CONTRACT_VERSION,
            "population_input": "imported_tiles" if population_file is None else "verified_allocation_artifact",
            "missing_population_policy": missing_population_policy,
        },
    )


def _build_leontief(io_dir: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Return sectors, the Leontief inverse, and annual final demand.

    L = (I-A)^-1 is the Leontief inverse.
    F010 + F100 is annual household and government final demand in USD millions.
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


def load_substation_economics(
    tiles_dir: Path,
    scaling_path: Path = CSWIM_ECON_PKL,
) -> gpd.GeoDataFrame:
    if not scaling_path.is_file():
        raise FileNotFoundError(
            f"required C-SWIM economic scaling input missing: {scaling_path}"
        )

    tiles = sorted(tiles_dir.glob("tile_*.gpkg"))
    if not tiles:
        raise FileNotFoundError(f"no tile_*.gpkg found under {tiles_dir}")

    dfs = []
    for tile in tiles:
        try:
            dfs.append(gpd.read_file(tile))
        except Exception as error:
            raise RuntimeError(f"cannot read economic tile {tile}: {error}") from error

    merged = gpd.GeoDataFrame(pd.concat(dfs, ignore_index=True), crs=dfs[0].crs)
    if "sub_id" in merged.columns:
        id_col = "sub_id"
    elif "name" in merged.columns:
        id_col = "name"
    else:
        raise ValueError(
            f"economic tiles under {tiles_dir} missing sub_id or name"
        )
    if "POP20" not in merged.columns:
        raise ValueError(f"economic tiles under {tiles_dir} missing POP20")

    gdp_cols = sorted(c for c in merged.columns if c.startswith("GDP_"))
    est_cols = sorted(c for c in merged.columns if c.startswith("EST_"))
    econ_cols = [*gdp_cols, *est_cols, "POP20"]
    _validate_economic_values(merged, econ_cols, tiles_dir)

    # sum across tiles per sub_id (service areas can span tile boundaries)
    sub_econ = (
        merged.sort_values(id_col)
        .groupby(id_col, as_index=False)
        .agg({**{c: "sum" for c in econ_cols}, "geometry": "first"})
    )
    sub_econ = gpd.GeoDataFrame(sub_econ, geometry="geometry", crs=merged.crs)
    sub_econ["sub_id"] = sub_econ[id_col].astype(str)

    try:
        with scaling_path.open("rb") as source:
            payload = pickle.load(source)
    except (OSError, pickle.UnpicklingError, EOFError) as error:
        raise RuntimeError(
            f"cannot read C-SWIM economic scaling input {scaling_path}: {error}"
        ) from error
    if not isinstance(payload, (tuple, list)) or len(payload) < 4:
        raise ValueError(
            f"C-SWIM economic scaling input {scaling_path} has invalid structure"
        )
    zcta_gdf = payload[3]
    if not hasattr(zcta_gdf, "columns"):
        raise ValueError(
            f"C-SWIM economic scaling input {scaling_path} has no ZCTA table"
        )

    missing_targets = sorted(set(econ_cols) - set(zcta_gdf.columns))
    if missing_targets:
        raise ValueError(
            f"C-SWIM economic scaling input {scaling_path} missing columns: "
            f"{missing_targets}"
        )
    _validate_economic_values(zcta_gdf, econ_cols, scaling_path)
    for column in econ_cols:
        target = float(zcta_gdf[column].sum())
        observed = float(sub_econ[column].sum())
        if column != "POP20" and target == 0.0 and observed == 0.0:
            log.info("%s is zero in source and tiles, preserving supplied zeros", column)
            continue
        if not np.isfinite(target) or target <= 0:
            raise ValueError(
                f"C-SWIM economic scaling target {column} must be positive, "
                f"got {target}"
            )
        if not np.isfinite(observed) or observed <= 0:
            raise ValueError(
                f"economic tile total {column} must be positive, got {observed}"
            )
        sub_econ[column] *= target / observed
    log.info("tile aggregates rescaled to C-SWIM ZCTA national totals")

    log.info("sub_econ: %d substations from %d tiles", len(sub_econ), len(tiles))
    return sub_econ


def _validate_economic_values(
    frame: pd.DataFrame,
    columns: list[str],
    source: Path,
) -> None:
    """Reject unknown or invalid values before aggregation can hide them."""
    for column in columns:
        raw = frame[column]
        values = pd.to_numeric(raw, errors="coerce")
        boolean = raw.map(lambda value: isinstance(value, (bool, np.bool_)))
        invalid = values.isna() | ~np.isfinite(values) | (values < 0) | boolean
        if invalid.any():
            raise ValueError(
                f"economic input {source}: {column} requires finite nonnegative "
                f"numeric values without missing cells, got {int(invalid.sum())} invalid"
            )
        frame[column] = values


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_population_allocation(
    path: Path,
    *,
    network_path: Path = NETWORK_DIR / "subs.parquet",
    source_path: Path = CSWIM_ECON_PKL,
    allow_incomplete: bool = False,
) -> gpd.GeoDataFrame:
    manifest_path = path.parent / "allocate_population.manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["producer"] != "allocate_population":
        raise ValueError(f"{manifest_path}: unexpected population producer")
    output_hashes = {record["sha256"] for record in manifest["outputs"] if record["kind"] == "file"}
    if _file_sha256(path) not in output_hashes:
        raise ValueError(f"{path}: population artifact checksum does not match its manifest")
    dependencies = {record["sha256"] for record in manifest["dependencies"] if record["kind"] == "file"}
    for dependency in (network_path, source_path):
        if _file_sha256(dependency) not in dependencies:
            raise ValueError(f"{path}: population allocation does not match input {dependency}")
    frame = gpd.read_parquet(path)
    required = {"SS_ID", "POP20", "schema_version", "allocation_method", "source_population_total_people", "scientific_status"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{path}: population allocation missing columns {missing}")
    if frame["SS_ID"].isna().any():
        raise ValueError(f"{path}: population allocation has missing asset IDs")
    frame["SS_ID"] = frame["SS_ID"].astype(str)
    expected = pd.read_parquet(network_path, columns=["SS_ID"])["SS_ID"].astype(str)
    if frame["SS_ID"].duplicated().any() or set(frame["SS_ID"]) != set(expected):
        raise ValueError(f"{path}: population allocation must cover the exact network asset set once")
    if not frame["schema_version"].eq("1.0.0").all():
        raise ValueError(f"{path}: unsupported population allocation schema")
    methods = frame["allocation_method"].unique()
    if len(methods) != 1 or methods[0] not in {"area", "developed_mask"}:
        raise ValueError(f"{path}: invalid population allocation method")
    if manifest["parameters"]["method"] != methods[0]:
        raise ValueError(f"{path}: population method differs from its manifest")
    _validate_economic_values(frame, ["source_population_total_people"], path)
    missing_population = frame["POP20"].isna()
    if missing_population.any():
        if not allow_incomplete:
            raise ValueError(f"{path}: POP20 requires finite nonnegative values without missing cells")
        if "source_geometry_supported" not in frame or not missing_population.eq(~frame["source_geometry_supported"]).all():
            raise ValueError(f"{path}: unknown population requires explicit absent source geography")
    _validate_economic_values(frame.loc[~missing_population].copy(), ["POP20"], path)
    totals = frame["source_population_total_people"].unique()
    if len(totals) != 1 or totals[0] <= 0 or not np.isclose(frame["POP20"].sum(), totals[0], rtol=1e-12, atol=1e-6):
        raise ValueError(f"{path}: population allocation does not conserve its source total")
    frame["sub_id"] = frame["SS_ID"]
    return frame


def _run_hazard_io(
    hazard: str,
    scenario: str,
    affected: gpd.GeoDataFrame,
    sub_econ: gpd.GeoDataFrame,
    sectors: list[str],
    L: np.ndarray,
    f_consumption: np.ndarray,
    pop_total: float,
    *,
    missing_population_policy: str = "error",
) -> dict:
    if missing_population_policy not in {"error", "propagate_null"}:
        raise ValueError(f"unsupported missing population policy: {missing_population_policy}")
    if not np.isfinite(pop_total) or pop_total <= 0:
        raise ValueError(f"economic population total must be positive, got {pop_total}")
    if affected["SS_ID"].astype(str).duplicated().any():
        raise ValueError(f"{hazard}: affected substation IDs must be unique")
    if sub_econ["sub_id"].astype(str).duplicated().any():
        raise ValueError(f"{hazard}: population substation IDs must be unique")

    zero = pd.Series(0.0, index=sectors)
    if len(affected) == 0:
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
            "n_missing_population": 0,
            "population_asset_coverage_fraction": 1.0,
            "covered_population": 0.0,
            "covered_delta_f": zero,
            "covered_delta_x": zero,
            "covered_direct_loss": 0.0,
            "covered_total_loss": 0.0,
        }

    affected = affected.copy()
    affected["SS_ID"] = affected["SS_ID"].astype(str)
    affected_e = affected.merge(
        sub_econ[["sub_id", "POP20"]],
        left_on="SS_ID", right_on="sub_id", how="left",
    )
    missing_population = affected_e["POP20"].isna()
    if missing_population.any() and missing_population_policy == "error":
        missing_ids = (
            affected_e.loc[missing_population, "SS_ID"]
            .astype(str)
            .drop_duplicates()
            .tolist()
        )
        raise ValueError(
            f"{hazard} affected substations missing POP20: {missing_ids[:5]}"
        )

    # geomag: weight population by mean_failure_prob (expected P(failure) per sub)
    if "mean_failure_prob" in affected_e.columns:
        probability = pd.to_numeric(affected_e["mean_failure_prob"], errors="coerce")
        if probability.isna().any() or not np.isfinite(probability).all() or not probability.between(0, 1).all():
            raise ValueError(f"{hazard}: failure probabilities must be finite and between 0 and 1")
        population_values = probability * affected_e["POP20"]
    else:
        population_values = affected_e["POP20"]
    covered_population = float(population_values.dropna().sum())
    complete = not missing_population.any()
    pop_affected = covered_population if complete else np.nan
    rho = covered_population / pop_total

    delta_f_arr = -(1.0 / DAYS_PER_YEAR) * rho * f_consumption
    delta_x_arr = L @ delta_f_arr

    delta_f = pd.Series(-delta_f_arr, index=sectors)
    delta_x = pd.Series(-delta_x_arr, index=sectors)

    direct_loss = float(delta_f.sum())
    total_loss  = float(delta_x.sum())
    covered_delta_f, covered_delta_x = delta_f.copy(), delta_x.copy()
    covered_direct_loss, covered_total_loss = direct_loss, total_loss
    if not complete:
        delta_f[:] = np.nan
        delta_x[:] = np.nan
        direct_loss = total_loss = np.nan
        log.warning("%s: %s affected assets lack population, complete economic estimates remain null",
                    hazard, int(missing_population.sum()))
    multiplier = total_loss / direct_loss if complete and direct_loss > 0 else (0.0 if complete else np.nan)

    log.info(
        "%s | affected %d  pop %.2fM  rho %.4f  direct $%.1fM  total $%.1fM  mult %.2fx",
        hazard, len(affected), pop_affected / 1e6, rho,
        direct_loss, total_loss,
        multiplier,
    )

    return {
        "scenario":      scenario,
        "n_affected":    len(affected),
        "pop_affected":  pop_affected,
        "delta_f":       delta_f,
        "delta_x":       delta_x,
        "direct_loss":   direct_loss,
        "total_loss":    total_loss,
        "multiplier":    multiplier,
        "failure_modes": affected["failure_mode"].value_counts().to_dict(),
        "n_missing_population": int(missing_population.sum()),
        "population_asset_coverage_fraction": float((~missing_population).mean()),
        "covered_population": covered_population,
        "covered_delta_f": covered_delta_f,
        "covered_delta_x": covered_delta_x,
        "covered_direct_loss": covered_direct_loss,
        "covered_total_loss": covered_total_loss,
    }


def main(
    *,
    force: bool = False,
    hotspots_dir: Path | None = None,
    population_file: Path | None = None,
    output_dir: Path | None = None,
    missing_population_policy: str = "error",
) -> int:
    directory = HOTSPOTS_DIR if hotspots_dir is None else hotspots_dir
    scalars_out, sector_out = _output_paths(hotspots_dir if output_dir is None else output_dir)
    for path in (IO_DIR, *((TILES_DIR,) if population_file is None else (population_file,))):
        if not path.exists():
            raise FileNotFoundError(f"{path} missing")
    if not CSWIM_ECON_PKL.is_file():
        raise FileNotFoundError(
            f"required C-SWIM economic scaling input missing: {CSWIM_ECON_PKL}"
        )

    affected_paths = _affected_input_paths(directory)
    missing_affected = [path for path in affected_paths if not path.is_file()]
    if missing_affected:
        raise FileNotFoundError(
            f"economic inputs missing affected substation files: {missing_affected}"
        )

    artifacts = (
        _artifacts(hotspots_dir) if population_file is None and output_dir is None and missing_population_policy == "error" else
        _artifacts(hotspots_dir, population_file=population_file, output_dir=output_dir,
                   missing_population_policy=missing_population_policy)
    )
    if not force and artifacts.is_current():
        log.info("outputs current from dependency manifest")
        return 0

    sectors, L, f_consumption = _build_leontief(IO_DIR)
    sub_econ = (
        load_substation_economics(TILES_DIR) if population_file is None else
        load_population_allocation(population_file, allow_incomplete=missing_population_policy == "propagate_null")
    )
    population_method = "imported_cswim_tiles" if population_file is None else str(sub_econ["allocation_method"].iloc[0])
    economic_scaling = "cswim_zcta_national_totals" if population_file is None else "zcta_population_conserved_per_source"
    pop_total = float(sub_econ["POP20"].sum())
    log.info("grid-served population total: %.2fM", pop_total / 1e6)

    results: dict[str, dict] = {}
    for hazard, contract in HAZARD_REGISTRY.items():
        aff_path = (
            directory / f"affected_subs_{contract.affected_stem}.parquet"
        )
        affected = gpd.read_parquet(aff_path)
        results[hazard] = _run_hazard_io(
            hazard,
            contract.basis_label,
            affected,
            sub_econ,
            sectors,
            L,
            f_consumption,
            pop_total,
            missing_population_policy=missing_population_policy,
        )

    if not results:
        log.error("no hazard results found, nothing written")
        return 1

    scalars = pd.DataFrame([
        {
            "schema_version": RISK_CONTRACT_VERSION,
            "hazard": hazard,
            "source_result_kind": get_hazard_contract(hazard).result_kind.value,
            "source_annualization_method": get_hazard_contract(
                hazard
            ).annualization_method.value,
            "probability_basis": get_hazard_contract(
                hazard
            ).probability_basis.value,
            "basis_label": result["scenario"],
            "economic_result_kind": "scenario_economic_loss",
            "economic_scaling": economic_scaling,
            "population_allocation_method": population_method,
            "n_affected_substations": result["n_affected"],
            "pop_affected_people": result["pop_affected"],
            "population_estimate_complete": result["n_missing_population"] == 0,
            "affected_substations_without_population": result["n_missing_population"],
            "population_asset_coverage_fraction": result["population_asset_coverage_fraction"],
            "covered_pop_affected_people": result["covered_population"],
            "covered_direct_loss_usd_millions_per_day": result["covered_direct_loss"],
            "covered_total_loss_usd_millions_per_day": result["covered_total_loss"],
            "direct_loss_usd_millions_per_day": result["direct_loss"],
            "total_loss_usd_millions_per_day": result["total_loss"],
            "multiplier_ratio": result["multiplier"],
            **{
                f"affected_substations_{mode}": count
                for mode, count in result["failure_modes"].items()
            },
        }
        for hazard, result in results.items()
    ])

    sector_rows = []
    for hazard, result in results.items():
        contract = get_hazard_contract(hazard)
        for sector in sectors:
            sector_rows.append(
                {
                    "schema_version": RISK_CONTRACT_VERSION,
                    "hazard": hazard,
                    "source_result_kind": contract.result_kind.value,
                    "basis_label": result["scenario"],
                    "economic_result_kind": "scenario_economic_loss",
                    "economic_scaling": economic_scaling,
                    "population_allocation_method": population_method,
                    "sector": sector,
                    "direct_loss_usd_millions_per_day": result["delta_f"][sector],
                    "total_loss_usd_millions_per_day": result["delta_x"][sector],
                    "population_estimate_complete": result["n_missing_population"] == 0,
                    "covered_direct_loss_usd_millions_per_day": result["covered_delta_f"][sector],
                    "covered_total_loss_usd_millions_per_day": result["covered_delta_x"][sector],
                }
            )
    sector_df = pd.DataFrame(sector_rows)

    atomic_write_parquet(scalars, scalars_out)
    atomic_write_parquet(sector_df, sector_out)
    artifacts.write_manifest()

    log.info("  %-12s %-35s %5s %7s %13s %12s %5s",
             "Hazard", "Scenario", "Subs", "Pop(M)", "Direct($M/d)", "Total($M/d)", "Mult")
    for h, r in results.items():
        log.info("  %-12s %-35s %5d %7.2f %13.1f %12.1f %5.2fx",
                 h, r["scenario"], r["n_affected"],
                 r["pop_affected"] / 1e6, r["direct_loss"],
                 r["total_loss"], r["multiplier"])

    log.info("wrote %s, %s", scalars_out, sector_out)
    return 0


def cli() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--hotspots-dir", type=Path)
    ap.add_argument("--population-file", type=Path)
    ap.add_argument("--output-dir", type=Path)
    ap.add_argument("--missing-population-policy", choices=("error", "propagate_null"), default="error")
    arguments = ap.parse_args()
    options = {"force": arguments.force, "hotspots_dir": arguments.hotspots_dir}
    if arguments.population_file is not None:
        options["population_file"] = arguments.population_file
    if arguments.output_dir is not None:
        options["output_dir"] = arguments.output_dir
    if arguments.missing_population_policy != "error":
        options["missing_population_policy"] = arguments.missing_population_policy
    sys.exit(main(**options))


if __name__ == "__main__":
    cli()
