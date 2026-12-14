# scripts/fragility.py
# Role: apply fragility and cost models to produce classified damage results
# Author: Dennies Bor
# Description: loads hazard hotspot parquets and cost-model outputs, runs
#              expected damage ratio computation for each hazard, writes
#              conditional damage and explicitly labeled proxy fields to
#              data/hotspots/{subs,lines}_edr.parquet, per hazard
#              affected_subs_{hazard}.parquet, and a scalar summary parquet.
#              Requires scripts/cost_model.py to have run first.

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from configs import HOTSPOTS_DIR
from configs import NETWORK_DIR
from configs import get_logger
from utils import DAYS_PER_YEAR
from utils import HAZARD_CONFIG
from utils import RISK_CONTRACT_VERSION
from utils import THRESHOLD
from utils import AnnualizationMethod
from utils import ArtifactSet
from utils import atomic_write_parquet
from utils import compute_edr
from utils import get_hazard_contract
from utils import integrate_loss_curve
from utils import load_subs

log = get_logger("fragility")

N_MC = 10_000
CV   = 0.12

SUBS_OUT   = HOTSPOTS_DIR / "subs_edr.parquet"
LINES_OUT  = HOTSPOTS_DIR / "lines_edr.parquet"
SCALAR_OUT = HOTSPOTS_DIR / "edr_scalars.parquet"


def _output_paths(hotspots_dir: Path | None) -> tuple[Path, Path, Path]:
    if hotspots_dir is None:
        return SUBS_OUT, LINES_OUT, SCALAR_OUT
    return tuple(hotspots_dir / path.name for path in (SUBS_OUT, LINES_OUT, SCALAR_OUT))


def _hazard_input_paths(hotspots_dir: Path | None = None) -> tuple[Path, ...]:
    directory = HOTSPOTS_DIR if hotspots_dir is None else hotspots_dir
    paths = []
    for config in HAZARD_CONFIG.values():
        paths.extend(
            (
                directory / f"{config['subs_file']}.parquet",
                directory / f"{config['lines_file']}.parquet",
            )
        )
    return tuple(paths)


def _affected_output_paths(hotspots_dir: Path | None = None) -> tuple[Path, ...]:
    directory = HOTSPOTS_DIR if hotspots_dir is None else hotspots_dir
    hazard_paths = tuple(
        directory / f"affected_subs_{hazard}.parquet"
        for hazard in HAZARD_CONFIG
    )
    return (*hazard_paths, directory / "affected_subs_geomag.parquet")


def _artifacts(hotspots_dir: Path | None = None) -> ArtifactSet:
    directory = HOTSPOTS_DIR if hotspots_dir is None else hotspots_dir
    return ArtifactSet.for_module(
        __file__,
        outputs=(
            *_output_paths(hotspots_dir),
            *_affected_output_paths(directory),
        ),
        dependencies=(
            NETWORK_DIR,
            directory / "subs_cost.parquet",
            directory / "lines_cost.parquet",
            directory / "affected_subs_geomag_100yr.parquet",
            *_hazard_input_paths(directory),
        ),
        parameters={
            "monte_carlo_samples": N_MC,
            "coefficient_of_variation": CV,
            "random_seed": 42,
            "geomag_return_period": 100,
            "risk_contract_version": RISK_CONTRACT_VERSION,
            "annual_rate_fields": {
                hazard: config["rate_col"]
                for hazard, config in HAZARD_CONFIG.items()
                if config["rate_col"] is not None
            },
            "result_kinds": {
                hazard: get_hazard_contract(hazard).result_kind.value
                for hazard in (*HAZARD_CONFIG, "geomag")
            },
        },
    )


def _merge_columns_by_key(
    left: pd.DataFrame,
    right: pd.DataFrame,
    columns: list[str],
    *,
    key: str,
    key_label: str,
    left_label: str,
    right_label: str,
    require_all: bool = True,
) -> pd.DataFrame:
    missing_left = sorted({key} - set(left.columns))
    missing_right = sorted({key, *columns} - set(right.columns))
    if missing_left:
        raise ValueError(f"{left_label} missing columns: {missing_left}")
    if missing_right:
        raise ValueError(f"{right_label} missing columns: {missing_right}")

    for frame, label in ((left, left_label), (right, right_label)):
        missing_key_count = int(frame[key].isna().sum())
        if missing_key_count:
            raise ValueError(
                f"{label} has {missing_key_count} missing {key_label}"
            )
        duplicate_keys = (
            frame.loc[frame[key].duplicated(keep=False), key]
            .astype(str)
            .drop_duplicates()
            .tolist()
        )
        if duplicate_keys:
            raise ValueError(
                f"{label} has duplicate {key_label}: {duplicate_keys[:5]}"
            )

    overlapping_columns = sorted(set(columns) & set(left.columns))
    if overlapping_columns:
        raise ValueError(
            f"{left_label} already has columns: {overlapping_columns}"
        )

    if require_all:
        missing_keys = (
            left.loc[~left[key].isin(right[key]), key]
            .astype(str)
            .tolist()
        )
        if missing_keys:
            raise ValueError(
                f"{right_label} is missing {key_label} required by "
                f"{left_label}: {missing_keys[:5]}"
            )

    return left.merge(
        right[[key, *columns]],
        on=key,
        how="left",
        sort=False,
        validate="one_to_one",
    )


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



def _curve_column_names(hazard: str) -> dict[str, str]:
    return {
        "aal": f"aal_{hazard}_usd_per_year",
        "edd": f"edd_{hazard}_usd_per_day",
        "interior": f"aal_{hazard}_interior_usd_per_year",
        "rare_tail": f"aal_{hazard}_rare_tail_usd_per_year",
        "frequent_tail": f"aal_{hazard}_frequent_tail_usd_per_year",
        "sensitivity": f"aal_{hazard}_sensitivity_usd_per_year",
    }


def _integrate_asset_curve(
    row: pd.Series,
    hazard: str,
    cfg: dict,
    *,
    scope: str,
) -> dict[str, float]:
    contract = get_hazard_contract(hazard)
    columns = _curve_column_names(hazard)
    points = cfg.get(f"{scope}_curve_points")
    curve_kind = cfg.get("curve_kind")
    if not points or curve_kind not in {
        "rate_at_intensity",
        "intensity_at_rate",
    }:
        raise ValueError(f"{hazard} {scope} curve configuration is incomplete")
    if (
        contract.curve_interpolation is None
        or contract.rare_tail_policy is None
        or contract.frequent_tail_policy is None
    ):
        raise ValueError(f"{hazard} risk contract is missing curve policies")

    observed = [
        pd.to_numeric(row[column], errors="coerce")
        for column, _ in points
    ]
    if any(pd.isna(value) for value in observed):
        return {column: np.nan for column in columns.values()}

    if curve_kind == "rate_at_intensity":
        rates = [float(value) for value in observed]
        intensities = [float(level) for _, level in points]
    else:
        rates = [float(rate) for _, rate in points]
        intensities = [float(value) for value in observed]

    if not all(np.isfinite(intensities)) or any(
        intensity < 0 for intensity in intensities
    ):
        raise ValueError(f"{hazard} {scope} curve has invalid intensities")
    if not all(np.isfinite(rates)) or any(rate < 0 for rate in rates):
        raise ValueError(f"{hazard} {scope} curve has invalid annual rates")

    replacement_cost = float(row["replacement_cost_usd"])
    if not np.isfinite(replacement_cost) or replacement_cost < 0:
        raise ValueError(
            f"{hazard} {scope} curve has invalid replacement cost"
        )
    asset_class = str(row["asset_class"]) if scope == "sub" else "line"
    losses = [
        compute_edr(intensity, asset_class, hazard) * replacement_cost
        for intensity in intensities
    ]
    canonical = integrate_loss_curve(
        rates,
        losses,
        interpolation=contract.curve_interpolation,
        rare_tail_policy=contract.rare_tail_policy,
        frequent_tail_policy=contract.frequent_tail_policy,
    )

    sensitivity = np.nan
    if contract.sensitivity_rare_tail_policy is not None:
        sensitivity = integrate_loss_curve(
            rates,
            losses,
            interpolation=contract.curve_interpolation,
            rare_tail_policy=contract.sensitivity_rare_tail_policy,
            frequent_tail_policy=contract.frequent_tail_policy,
        ).aal_usd_per_year

    return {
        columns["aal"]: canonical.aal_usd_per_year,
        columns["edd"]: canonical.aal_usd_per_year / DAYS_PER_YEAR,
        columns["interior"]: canonical.interior_usd_per_year,
        columns["rare_tail"]: canonical.rare_tail_usd_per_year,
        columns["frequent_tail"]: canonical.frequent_tail_usd_per_year,
        columns["sensitivity"]: sensitivity,
    }


def _add_loss_columns(
    frame: pd.DataFrame,
    hazard: str,
    cfg: dict,
    *,
    scope: str = "sub",
) -> tuple[str, str, str, str]:
    if scope not in {"sub", "line"}:
        raise ValueError(f"{hazard} has invalid asset scope {scope}")
    contract = get_hazard_contract(hazard)
    damage_col = f"damage_{hazard}_usd"
    proxy_col = f"annualized_proxy_{hazard}_usd_per_year"
    curve_columns = _curve_column_names(hazard)
    aal_col = curve_columns["aal"]
    edd_col = curve_columns["edd"]

    frame[damage_col] = frame[f"edr_{hazard}"] * frame["replacement_cost_usd"]
    if contract.annualization_method == AnnualizationMethod.HAZARD_CURVE:
        curve_points = cfg.get(f"{scope}_curve_points", ())
        required_curve_columns = {
            column for column, _ in curve_points
        }
        missing_curve_columns = sorted(
            required_curve_columns - set(frame.columns)
        )
        if missing_curve_columns:
            raise ValueError(
                f"{hazard} {scope} input missing curve columns: "
                f"{missing_curve_columns}"
            )
        frame[proxy_col] = np.nan
        integrated = frame.apply(
            _integrate_asset_curve,
            axis=1,
            hazard=hazard,
            cfg=cfg,
            scope=scope,
            result_type="expand",
        )
        for column in curve_columns.values():
            frame[column] = integrated[column]
    elif contract.annualization_method == AnnualizationMethod.SINGLE_RP_PROXY:
        if contract.return_period_years is None:
            raise ValueError(f"{hazard} contract missing return period in years")
        frame[proxy_col] = frame[damage_col] / contract.return_period_years
        frame[aal_col] = np.nan
        frame[edd_col] = np.nan
    elif contract.annualization_method == AnnualizationMethod.ANNUAL_RATE_PROXY:
        rate_fields = cfg["rate_col"]
        if not isinstance(rate_fields, dict) or scope not in rate_fields:
            raise ValueError(f"{hazard} {scope} input has no declared annual rate field")
        rate_col = rate_fields[scope]
        if rate_col is None or rate_col not in frame.columns:
            raise ValueError(f"{hazard} {scope} input missing annual rate field {rate_col}")
        source_rates = frame[rate_col]
        rates = pd.to_numeric(source_rates, errors="coerce").astype(float)
        invalid_rates = source_rates.notna() & (
            ~np.isfinite(rates)
            | (rates < 0)
            | source_rates.map(lambda value: isinstance(value, (bool, np.bool_)))
        )
        if invalid_rates.any():
            raise ValueError(
                f"{hazard} {scope} input has {int(invalid_rates.sum())} invalid annual rates "
                f"in {rate_col}"
            )
        frame[proxy_col] = frame[damage_col] * rates
        frame[aal_col] = np.nan
        frame[edd_col] = np.nan
    elif contract.annualization_method == AnnualizationMethod.SCENARIO_ONLY:
        frame[proxy_col] = np.nan
        frame[aal_col] = np.nan
        frame[edd_col] = np.nan
    else:
        raise ValueError(
            f"{hazard} annualization method "
            f"{contract.annualization_method.value} is unsupported"
        )

    return damage_col, proxy_col, aal_col, edd_col


def _sum_metric(
    frame: pd.DataFrame,
    column: str,
    mask: pd.Series | None = None,
) -> float:
    """Sum available assets. Empty or entirely missing support stays missing."""
    values = frame.loc[mask, column] if mask is not None else frame[column]
    total = values.sum(min_count=1)
    return np.nan if pd.isna(total) else float(total)


def _sum_optional_metric(frame: pd.DataFrame, column: str) -> float:
    if column not in frame.columns:
        return np.nan
    return _sum_metric(frame, column)


def _metric_coverage(frame: pd.DataFrame, column: str) -> tuple[float, float]:
    """Report availability over the supplied asset rows, including real zeros."""
    if column not in frame.columns:
        return np.nan, np.nan
    missing = int(frame[column].isna().sum())
    coverage = float(frame[column].notna().mean()) if len(frame) else np.nan
    return coverage, float(missing)


def _incomplete_curve_hazards(eligible: pd.DataFrame) -> list[str]:
    coverage_columns = [
        "sub_aal_coverage_fraction",
        "line_aal_coverage_fraction",
    ]
    required_columns = {"hazard", *coverage_columns}
    missing_columns = sorted(required_columns - set(eligible.columns))
    if missing_columns:
        raise ValueError(
            "eligible probabilistic results missing coverage columns: "
            f"{missing_columns}"
        )

    coverage = eligible[coverage_columns].apply(
        pd.to_numeric,
        errors="coerce",
    )
    invalid = (
        coverage.isna()
        | (coverage < 0)
        | (coverage > 1)
    )
    if invalid.any().any():
        raise ValueError(
            "eligible probabilistic results contain invalid curve coverage"
        )
    incomplete = coverage.lt(1.0).any(axis=1)
    return eligible.loc[incomplete, "hazard"].astype(str).tolist()


def _run_hazard(
    hazard: str,
    cfg: dict,
    subs_cost: gpd.GeoDataFrame,
    lines_cost: gpd.GeoDataFrame,
    sub_line_map: pd.DataFrame,
    sub_gdf: gpd.GeoDataFrame,
    *,
    hotspots_dir: Path | None = None,
) -> dict:
    directory = HOTSPOTS_DIR if hotspots_dir is None else hotspots_dir
    subs_path = directory / f"{cfg['subs_file']}.parquet"
    lines_path = directory / f"{cfg['lines_file']}.parquet"
    subs_raw = gpd.read_parquet(subs_path)
    lines_raw = gpd.read_parquet(lines_path)
    for frame, path, column in (
        (subs_raw, subs_path, cfg["sub_im_col"]),
        (lines_raw, lines_path, cfg["line_im_col"]),
    ):
        if column not in frame.columns:
            raise ValueError(f"{path}: {hazard} input missing intensity field {column}")
    transform = cfg["im_transform"]

    subs_base = subs_raw.drop(
        columns=["asset_class", "replacement_cost_usd", "volt_snap"],
        errors="ignore",
    ).copy()
    subs_out = _merge_columns_by_key(
        subs_base,
        subs_cost,
        ["asset_class", "volt_snap", "replacement_cost_usd"],
        key="SS_ID",
        key_label="substation IDs",
        left_label=f"{hazard} hazard substations",
        right_label="substation costs",
    )
    im_col = cfg["sub_im_col"]
    subs_out[f"im_{hazard}"] = subs_out[im_col].apply(
        lambda x: transform(x) if transform and pd.notna(x) else x
    )
    subs_out[f"edr_{hazard}"] = subs_out.apply(
        lambda r: compute_edr(r[f"im_{hazard}"], r["asset_class"], hazard), axis=1
    )
    sub_damage_col, sub_proxy_col, sub_aal_col, sub_edd_col = _add_loss_columns(
        subs_out,
        hazard,
        cfg,
        scope="sub",
    )

    lines_base = lines_raw.drop(
        columns=["replacement_cost_usd", "volt_snap"],
        errors="ignore",
    ).copy()
    lines_out = _merge_columns_by_key(
        lines_base,
        lines_cost,
        ["replacement_cost_usd", "volt_snap"],
        key="name",
        key_label="line names",
        left_label=f"{hazard} hazard lines",
        right_label="line costs",
    )
    line_im_col = cfg["line_im_col"]
    lines_out[f"im_{hazard}"] = lines_out[line_im_col].apply(
        lambda x: transform(x) if transform and pd.notna(x) else x
    )
    lines_out[f"edr_{hazard}"] = lines_out[f"im_{hazard}"].apply(
        lambda im: compute_edr(im, "line", hazard)
    )
    line_damage_col, line_proxy_col, line_aal_col, line_edd_col = _add_loss_columns(
        lines_out,
        hazard,
        cfg,
        scope="line",
    )

    sm_fail = subs_out[f"edr_{hazard}"] >= THRESHOLD
    sm_exp  = (subs_out[f"edr_{hazard}"] > 0) & ~sm_fail
    lm_fail = lines_out[f"edr_{hazard}"] >= THRESHOLD
    lm_exp  = (lines_out[f"edr_{hazard}"] > 0) & ~lm_fail

    contract = get_hazard_contract(hazard)
    sub_damage = _sum_metric(subs_out, sub_damage_col)
    line_damage = _sum_metric(lines_out, line_damage_col)
    sub_proxy = _sum_metric(subs_out, sub_proxy_col)
    line_proxy = _sum_metric(lines_out, line_proxy_col)
    sub_aal = _sum_metric(subs_out, sub_aal_col)
    line_aal = _sum_metric(lines_out, line_aal_col)
    sub_edd = _sum_metric(subs_out, sub_edd_col)
    line_edd = _sum_metric(lines_out, line_edd_col)
    sub_damage_coverage, sub_damage_missing = _metric_coverage(
        subs_out, sub_damage_col
    )
    line_damage_coverage, line_damage_missing = _metric_coverage(
        lines_out, line_damage_col
    )
    for scope, missing, count in (
        ("substations", sub_damage_missing, len(subs_out)),
        ("lines", line_damage_missing, len(lines_out)),
    ):
        if missing:
            log.warning(
                "%s | %s | damage unavailable for %s of %s assets. "
                "Damage sums have partial coverage and include "
                "only available values",
                hazard,
                scope,
                int(missing),
                count,
            )
    sub_proxy_coverage = line_proxy_coverage = np.nan
    sub_proxy_missing = line_proxy_missing = np.nan
    if contract.annualization_method in {
        AnnualizationMethod.ANNUAL_RATE_PROXY,
        AnnualizationMethod.SINGLE_RP_PROXY,
    }:
        sub_proxy_coverage, sub_proxy_missing = _metric_coverage(subs_out, sub_proxy_col)
        line_proxy_coverage, line_proxy_missing = _metric_coverage(lines_out, line_proxy_col)
        for scope, missing, count in (
            ("substations", sub_proxy_missing, len(subs_out)),
            ("lines", line_proxy_missing, len(lines_out)),
        ):
            if missing:
                log.warning(
                    "%s | %s | annualized proxy unavailable for %s of %s assets. "
                    "Proxy sums have partial coverage and include only available values",
                    hazard, scope, int(missing), count,
                )
    sub_aal_coverage, sub_aal_missing = _metric_coverage(
        subs_out,
        sub_aal_col,
    )
    line_aal_coverage, line_aal_missing = _metric_coverage(
        lines_out,
        line_aal_col,
    )
    curve_columns = _curve_column_names(hazard)
    if not contract.probabilistic_total_eligible:
        sub_aal_coverage = np.nan
        line_aal_coverage = np.nan
        sub_aal_missing = np.nan
        line_aal_missing = np.nan

    rng = np.random.default_rng(42)
    total_damage_sigma = (
        (sub_damage + line_damage) * rng.normal(1.0, CV, N_MC)
    ).std()
    total_proxy_sigma = (
        (sub_proxy + line_proxy) * rng.normal(1.0, CV, N_MC)
    ).std() if np.isfinite(sub_proxy + line_proxy) else np.nan

    failed_lines_arr = lines_out[lm_fail]["name"].astype(str).values
    failed_subs_arr = subs_out[sm_fail]["SS_ID"].values
    affected = get_affected_subs(
        failed_lines_arr,
        failed_subs_arr,
        sub_line_map,
        sub_gdf,
    )

    log.info(
        "%s | %s | conditional damage: subs $%.2fM, lines $%.2fM, "
        "affected substations: %d",
        hazard,
        contract.result_kind.value,
        sub_damage / 1e6,
        line_damage / 1e6,
        len(affected),
    )

    return {
        "schema_version": RISK_CONTRACT_VERSION,
        "result_kind": contract.result_kind.value,
        "annualization_method": contract.annualization_method.value,
        "probability_basis": contract.probability_basis.value,
        "basis_label": contract.basis_label,
        "probabilistic_total_eligible": contract.probabilistic_total_eligible,
        "curve_interpolation": (
            contract.curve_interpolation.value
            if contract.curve_interpolation is not None
            else None
        ),
        "rare_tail_policy": (
            contract.rare_tail_policy.value
            if contract.rare_tail_policy is not None
            else None
        ),
        "frequent_tail_policy": (
            contract.frequent_tail_policy.value
            if contract.frequent_tail_policy is not None
            else None
        ),
        "sensitivity_rare_tail_policy": (
            contract.sensitivity_rare_tail_policy.value
            if contract.sensitivity_rare_tail_policy is not None
            else None
        ),
        "subs": subs_out,
        "lines": lines_out,
        "affected_subs": affected,
        "sub_damage_usd": sub_damage,
        "line_damage_usd": line_damage,
        "sub_damage_coverage_fraction": sub_damage_coverage,
        "line_damage_coverage_fraction": line_damage_coverage,
        "sub_damage_missing_asset_count": sub_damage_missing,
        "line_damage_missing_asset_count": line_damage_missing,
        "sub_damage_failed_usd": _sum_metric(subs_out, sub_damage_col, sm_fail),
        "sub_damage_exposed_usd": _sum_metric(subs_out, sub_damage_col, sm_exp),
        "line_damage_failed_usd": _sum_metric(lines_out, line_damage_col, lm_fail),
        "line_damage_exposed_usd": _sum_metric(lines_out, line_damage_col, lm_exp),
        "total_damage_sigma_usd": total_damage_sigma,
        "sub_annualized_proxy_usd_per_year": sub_proxy,
        "line_annualized_proxy_usd_per_year": line_proxy,
        "sub_annualized_proxy_coverage_fraction": sub_proxy_coverage,
        "line_annualized_proxy_coverage_fraction": line_proxy_coverage,
        "sub_annualized_proxy_missing_asset_count": sub_proxy_missing,
        "line_annualized_proxy_missing_asset_count": line_proxy_missing,
        "sub_annualized_proxy_failed_usd_per_year": _sum_metric(
            subs_out, sub_proxy_col, sm_fail
        ),
        "sub_annualized_proxy_exposed_usd_per_year": _sum_metric(
            subs_out, sub_proxy_col, sm_exp
        ),
        "line_annualized_proxy_failed_usd_per_year": _sum_metric(
            lines_out, line_proxy_col, lm_fail
        ),
        "line_annualized_proxy_exposed_usd_per_year": _sum_metric(
            lines_out, line_proxy_col, lm_exp
        ),
        "total_annualized_proxy_sigma_usd_per_year": total_proxy_sigma,
        "sub_aal_usd_per_year": sub_aal,
        "line_aal_usd_per_year": line_aal,
        "sub_aal_interior_usd_per_year": _sum_optional_metric(
            subs_out,
            curve_columns["interior"],
        ),
        "line_aal_interior_usd_per_year": _sum_optional_metric(
            lines_out,
            curve_columns["interior"],
        ),
        "sub_aal_rare_tail_usd_per_year": _sum_optional_metric(
            subs_out,
            curve_columns["rare_tail"],
        ),
        "line_aal_rare_tail_usd_per_year": _sum_optional_metric(
            lines_out,
            curve_columns["rare_tail"],
        ),
        "sub_aal_frequent_tail_usd_per_year": _sum_optional_metric(
            subs_out,
            curve_columns["frequent_tail"],
        ),
        "line_aal_frequent_tail_usd_per_year": _sum_optional_metric(
            lines_out,
            curve_columns["frequent_tail"],
        ),
        "sub_aal_sensitivity_usd_per_year": _sum_optional_metric(
            subs_out,
            curve_columns["sensitivity"],
        ),
        "line_aal_sensitivity_usd_per_year": _sum_optional_metric(
            lines_out,
            curve_columns["sensitivity"],
        ),
        "sub_aal_coverage_fraction": sub_aal_coverage,
        "line_aal_coverage_fraction": line_aal_coverage,
        "sub_aal_missing_asset_count": sub_aal_missing,
        "line_aal_missing_asset_count": line_aal_missing,
        "sub_edd_usd_per_day": sub_edd,
        "line_edd_usd_per_day": line_edd,
        "mean_edr_sub": subs_out[f"edr_{hazard}"].mean(),
        "mean_edr_line": lines_out[f"edr_{hazard}"].mean(),
    }


def _run_geomag(
    subs_cost: gpd.GeoDataFrame,
    rp: int = 100,
    *,
    hotspots_dir: Path | None = None,
) -> dict:
    """Calculate conditional damage and a labeled proxy for geomagnetic storms."""
    contract = get_hazard_contract("geomag")
    if contract.return_period_years != float(rp):
        raise ValueError(
            f"geomag contract uses {contract.return_period_years} years, got {rp}"
        )

    directory = HOTSPOTS_DIR if hotspots_dir is None else hotspots_dir
    aff_path = directory / f"affected_subs_geomag_{rp}yr.parquet"
    if not aff_path.exists():
        raise FileNotFoundError(
            f"{aff_path.name} missing, run scripts/hazard_geomag.py --rp {rp} first"
        )

    aff = gpd.read_parquet(aff_path)
    aff["SS_ID"] = aff["SS_ID"].astype(str)
    failure_probability = pd.to_numeric(aff["mean_failure_prob"], errors="coerce")
    invalid_probability = (
        failure_probability.isna()
        | ~np.isfinite(failure_probability)
        | (failure_probability < 0)
        | (failure_probability > 1)
    )
    if invalid_probability.any():
        raise ValueError(
            "geomag input has "
            f"{int(invalid_probability.sum())} invalid failure probabilities"
        )

    merged = _merge_columns_by_key(
        aff[["SS_ID", "mean_failure_prob", "failure_mode", "geometry"]],
        subs_cost,
        ["replacement_cost_usd"],
        key="SS_ID",
        key_label="substation IDs",
        left_label=f"geomagnetic substations for {rp} years",
        right_label="substation costs",
    )
    damage_col = "damage_geomag_usd"
    proxy_col = "annualized_proxy_geomag_usd_per_year"
    merged["edr_geomag"] = merged["mean_failure_prob"]
    merged[damage_col] = (
        merged["mean_failure_prob"] * merged["replacement_cost_usd"]
    )
    merged[proxy_col] = merged[damage_col] / rp
    merged["aal_geomag_usd_per_year"] = np.nan
    merged["edd_geomag_usd_per_day"] = np.nan

    failed = merged["edr_geomag"] >= THRESHOLD
    exposed = (merged["edr_geomag"] > 0) & ~failed
    sub_damage = _sum_metric(merged, damage_col)
    sub_proxy = _sum_metric(merged, proxy_col)
    rng = np.random.default_rng(42)
    total_damage_sigma = (
        sub_damage * rng.normal(1.0, CV, N_MC)
    ).std()
    total_proxy_sigma = (
        sub_proxy * rng.normal(1.0, CV, N_MC)
    ).std()

    log.info(
        "geomag | annualized_proxy | conditional damage $%.2fM, "
        "proxy $%.2fM/year, exposed substations: %d",
        sub_damage / 1e6,
        sub_proxy / 1e6,
        len(merged),
    )

    return {
        "schema_version": RISK_CONTRACT_VERSION,
        "result_kind": contract.result_kind.value,
        "annualization_method": contract.annualization_method.value,
        "probability_basis": contract.probability_basis.value,
        "basis_label": contract.basis_label,
        "probabilistic_total_eligible": contract.probabilistic_total_eligible,
        "curve_interpolation": None,
        "rare_tail_policy": None,
        "frequent_tail_policy": None,
        "sensitivity_rare_tail_policy": None,
        "subs": merged,
        "lines": None,
        "affected_subs": aff,
        "sub_damage_usd": sub_damage,
        "line_damage_usd": 0.0,
        # This branch receives an affected subset, not the full asset population.
        "sub_damage_coverage_fraction": np.nan,
        "line_damage_coverage_fraction": np.nan,
        "sub_damage_missing_asset_count": np.nan,
        "line_damage_missing_asset_count": np.nan,
        "sub_damage_failed_usd": _sum_metric(merged, damage_col, failed),
        "sub_damage_exposed_usd": _sum_metric(merged, damage_col, exposed),
        "line_damage_failed_usd": 0.0,
        "line_damage_exposed_usd": 0.0,
        "total_damage_sigma_usd": total_damage_sigma,
        "sub_annualized_proxy_usd_per_year": sub_proxy,
        "line_annualized_proxy_usd_per_year": 0.0,
        "sub_annualized_proxy_coverage_fraction": np.nan,
        "line_annualized_proxy_coverage_fraction": np.nan,
        "sub_annualized_proxy_missing_asset_count": np.nan,
        "line_annualized_proxy_missing_asset_count": np.nan,
        "sub_annualized_proxy_failed_usd_per_year": _sum_metric(
            merged, proxy_col, failed
        ),
        "sub_annualized_proxy_exposed_usd_per_year": _sum_metric(
            merged, proxy_col, exposed
        ),
        "line_annualized_proxy_failed_usd_per_year": 0.0,
        "line_annualized_proxy_exposed_usd_per_year": 0.0,
        "total_annualized_proxy_sigma_usd_per_year": total_proxy_sigma,
        "sub_aal_usd_per_year": np.nan,
        "line_aal_usd_per_year": np.nan,
        "sub_aal_interior_usd_per_year": np.nan,
        "line_aal_interior_usd_per_year": np.nan,
        "sub_aal_rare_tail_usd_per_year": np.nan,
        "line_aal_rare_tail_usd_per_year": np.nan,
        "sub_aal_frequent_tail_usd_per_year": np.nan,
        "line_aal_frequent_tail_usd_per_year": np.nan,
        "sub_aal_sensitivity_usd_per_year": np.nan,
        "line_aal_sensitivity_usd_per_year": np.nan,
        "sub_aal_coverage_fraction": np.nan,
        "line_aal_coverage_fraction": np.nan,
        "sub_aal_missing_asset_count": np.nan,
        "line_aal_missing_asset_count": np.nan,
        "sub_edd_usd_per_day": np.nan,
        "line_edd_usd_per_day": np.nan,
        "mean_edr_sub": merged["mean_failure_prob"].mean(),
        "mean_edr_line": 0.0,
    }


def main(*, force: bool = False, hotspots_dir: Path | None = None) -> int:
    directory = HOTSPOTS_DIR if hotspots_dir is None else hotspots_dir
    subs_out, lines_out, scalar_out = _output_paths(hotspots_dir)
    artifacts = _artifacts(hotspots_dir)
    if not force and artifacts.is_current():
        log.info("outputs current from dependency manifest")
        return 0

    for p in (directory / "subs_cost.parquet", directory / "lines_cost.parquet"):
        if not p.exists():
            raise FileNotFoundError(f"{p.name} missing -- run scripts/cost_model.py first")

    subs_cost  = gpd.read_parquet(directory / "subs_cost.parquet")
    lines_cost = gpd.read_parquet(directory / "lines_cost.parquet")
    sub_gdf    = load_subs()
    sub_line_map = _build_sub_line_map(sub_gdf)
    log.info("sub-line map: %d pairs", len(sub_line_map))

    results: dict[str, dict] = {}
    for hazard, cfg in HAZARD_CONFIG.items():
        results[hazard] = _run_hazard(
            hazard, cfg, subs_cost, lines_cost, sub_line_map, sub_gdf,
            hotspots_dir=directory,
        )

    results["geomag"] = _run_geomag(subs_cost, rp=100, hotspots_dir=directory)

    # wide subs parquet: cost columns + all hazard EDR columns
    subs_edr = subs_cost[["SS_ID", "asset_class", "volt_snap", "replacement_cost_usd", "geometry"]].copy()
    for hazard, r in results.items():
        if r["subs"] is None:
            continue
        result_cols = [
            column
            for column in r["subs"].columns
            if any(
                column.startswith(prefix)
                for prefix in (
                    "edr_",
                    "damage_",
                    "annualized_proxy_",
                    "aal_",
                    "edd_",
                    "im_",
                )
            )
        ]
        subs_edr = _merge_columns_by_key(
            subs_edr,
            r["subs"],
            result_cols,
            key="SS_ID",
            key_label="substation IDs",
            left_label="substation cost table",
            right_label=f"{hazard} substation results",
            require_all=hazard != "geomag",
        )

    # Stable line names preserve asset identity across hazard results.
    lines_edr = lines_cost[
        ["name", "geometry", "volt_snap", "replacement_cost_usd"]
    ].copy()
    for hazard, r in results.items():
        if r["lines"] is None:
            continue
        result_cols = [
            column
            for column in r["lines"].columns
            if any(
                column.startswith(prefix)
                for prefix in (
                    "edr_",
                    "damage_",
                    "annualized_proxy_",
                    "aal_",
                    "edd_",
                    "im_",
                )
            )
        ]
        lines_edr = _merge_columns_by_key(
            lines_edr,
            r["lines"],
            result_cols,
            key="name",
            key_label="line names",
            left_label="line cost table",
            right_label=f"{hazard} line results",
        )

    atomic_write_parquet(subs_edr, subs_out)
    atomic_write_parquet(lines_edr, lines_out)

    for hazard, r in results.items():
        aff = r["affected_subs"].copy()
        aff["hazard"] = hazard
        atomic_write_parquet(
            aff,
            directory / f"affected_subs_{hazard}.parquet",
        )

    scalars = pd.DataFrame([
        {
            "schema_version": r["schema_version"],
            "hazard": h,
            "result_kind": r["result_kind"],
            "annualization_method": r["annualization_method"],
            "probability_basis": r["probability_basis"],
            "basis_label": r["basis_label"],
            "probabilistic_total_eligible": r[
                "probabilistic_total_eligible"
            ],
            "curve_interpolation": r["curve_interpolation"],
            "rare_tail_policy": r["rare_tail_policy"],
            "frequent_tail_policy": r["frequent_tail_policy"],
            "sensitivity_rare_tail_policy": r[
                "sensitivity_rare_tail_policy"
            ],
            "sub_damage_usd": r["sub_damage_usd"],
            "line_damage_usd": r["line_damage_usd"],
            "sub_damage_coverage_fraction": r["sub_damage_coverage_fraction"],
            "line_damage_coverage_fraction": r["line_damage_coverage_fraction"],
            "sub_damage_missing_asset_count": r["sub_damage_missing_asset_count"],
            "line_damage_missing_asset_count": r["line_damage_missing_asset_count"],
            "sub_damage_failed_usd": r["sub_damage_failed_usd"],
            "sub_damage_exposed_usd": r["sub_damage_exposed_usd"],
            "line_damage_failed_usd": r["line_damage_failed_usd"],
            "line_damage_exposed_usd": r["line_damage_exposed_usd"],
            "total_damage_sigma_usd": r["total_damage_sigma_usd"],
            "sub_annualized_proxy_usd_per_year": r[
                "sub_annualized_proxy_usd_per_year"
            ],
            "line_annualized_proxy_usd_per_year": r[
                "line_annualized_proxy_usd_per_year"
            ],
            "sub_annualized_proxy_coverage_fraction": r[
                "sub_annualized_proxy_coverage_fraction"
            ],
            "line_annualized_proxy_coverage_fraction": r[
                "line_annualized_proxy_coverage_fraction"
            ],
            "sub_annualized_proxy_missing_asset_count": r[
                "sub_annualized_proxy_missing_asset_count"
            ],
            "line_annualized_proxy_missing_asset_count": r[
                "line_annualized_proxy_missing_asset_count"
            ],
            "sub_annualized_proxy_failed_usd_per_year": r[
                "sub_annualized_proxy_failed_usd_per_year"
            ],
            "sub_annualized_proxy_exposed_usd_per_year": r[
                "sub_annualized_proxy_exposed_usd_per_year"
            ],
            "line_annualized_proxy_failed_usd_per_year": r[
                "line_annualized_proxy_failed_usd_per_year"
            ],
            "line_annualized_proxy_exposed_usd_per_year": r[
                "line_annualized_proxy_exposed_usd_per_year"
            ],
            "total_annualized_proxy_sigma_usd_per_year": r[
                "total_annualized_proxy_sigma_usd_per_year"
            ],
            "sub_aal_usd_per_year": r["sub_aal_usd_per_year"],
            "line_aal_usd_per_year": r["line_aal_usd_per_year"],
            "sub_aal_interior_usd_per_year": r[
                "sub_aal_interior_usd_per_year"
            ],
            "line_aal_interior_usd_per_year": r[
                "line_aal_interior_usd_per_year"
            ],
            "sub_aal_rare_tail_usd_per_year": r[
                "sub_aal_rare_tail_usd_per_year"
            ],
            "line_aal_rare_tail_usd_per_year": r[
                "line_aal_rare_tail_usd_per_year"
            ],
            "sub_aal_frequent_tail_usd_per_year": r[
                "sub_aal_frequent_tail_usd_per_year"
            ],
            "line_aal_frequent_tail_usd_per_year": r[
                "line_aal_frequent_tail_usd_per_year"
            ],
            "sub_aal_sensitivity_usd_per_year": r[
                "sub_aal_sensitivity_usd_per_year"
            ],
            "line_aal_sensitivity_usd_per_year": r[
                "line_aal_sensitivity_usd_per_year"
            ],
            "sub_aal_coverage_fraction": r["sub_aal_coverage_fraction"],
            "line_aal_coverage_fraction": r["line_aal_coverage_fraction"],
            "sub_aal_missing_asset_count": r[
                "sub_aal_missing_asset_count"
            ],
            "line_aal_missing_asset_count": r[
                "line_aal_missing_asset_count"
            ],
            "sub_edd_usd_per_day": r["sub_edd_usd_per_day"],
            "line_edd_usd_per_day": r["line_edd_usd_per_day"],
            "mean_edr_sub": r["mean_edr_sub"],
            "mean_edr_line": r["mean_edr_line"],
        }
        for h, r in results.items()
    ])
    atomic_write_parquet(scalars, scalar_out)
    artifacts.write_manifest()

    for hazard, result in results.items():
        conditional_damage = (
            result["sub_damage_usd"] + result["line_damage_usd"]
        )
        if result["probabilistic_total_eligible"]:
            annual_value = (
                result["sub_aal_usd_per_year"]
                + result["line_aal_usd_per_year"]
            )
            annual_label = "AAL"
        else:
            annual_value = (
                result["sub_annualized_proxy_usd_per_year"]
                + result["line_annualized_proxy_usd_per_year"]
            )
            annual_label = "annualized proxy"
        log.info(
            "%s | %s | conditional damage $%.3fB | %s $%.3fM/year",
            hazard,
            result["result_kind"],
            conditional_damage / 1e9,
            annual_label,
            annual_value / 1e6,
        )

    eligible = scalars[scalars["probabilistic_total_eligible"]]
    if eligible.empty:
        log.warning(
            "probabilistic AAL and EDD totals are not emitted because no current "
            "hazard result has a curve or catalog method"
        )
    else:
        required = [
            "sub_aal_usd_per_year",
            "line_aal_usd_per_year",
            "sub_edd_usd_per_day",
            "line_edd_usd_per_day",
        ]
        affected = _incomplete_curve_hazards(eligible)
        if affected:
            log.warning(
                "probabilistic total withheld because curve coverage is "
                "incomplete for hazards: %s",
                affected,
            )
            log.info(
                "wrote %s, %s, %s",
                subs_out,
                lines_out,
                scalar_out,
            )
            return 0
        if eligible[required].isna().any().any():
            raise ValueError(
                "eligible probabilistic results contain missing AAL or EDD"
            )
        total_aal = (
            eligible["sub_aal_usd_per_year"]
            + eligible["line_aal_usd_per_year"]
        ).sum()
        total_edd = (
            eligible["sub_edd_usd_per_day"]
            + eligible["line_edd_usd_per_day"]
        ).sum()
        log.info(
            "probabilistic total | AAL $%.3fB/year | EDD $%.3fM/day",
            total_aal / 1e9,
            total_edd / 1e6,
        )
    log.info("wrote %s, %s, %s", subs_out, lines_out, scalar_out)
    return 0


def cli() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--hotspots-dir", type=Path)
    arguments = ap.parse_args()
    sys.exit(main(force=arguments.force, hotspots_dir=arguments.hotspots_dir))


if __name__ == "__main__":
    cli()
