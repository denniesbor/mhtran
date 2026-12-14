# Role: shared probability, annualization, and result classification contract
# Author: Dennies Bor
# Description: defines canonical loss units, hazard evidence classes, eligibility
#              for probabilistic totals, and explicit legacy column migration.

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import asdict
from dataclasses import dataclass
from enum import StrEnum

import pandas as pd


DAYS_PER_YEAR = 365.2425
RISK_CONTRACT_VERSION = "2.2.0"
VALIDATION_CONTRACT_VERSION = "1.1.0"

EARTHQUAKE_PGA_LEVELS_G = (
    0.00233,
    0.0035,
    0.00524,
    0.00786,
    0.0118,
    0.0177,
    0.0265,
    0.0398,
    0.0597,
    0.0896,
    0.134,
    0.202,
    0.302,
    0.454,
    0.68,
    1.02,
    1.53,
    2.3,
    3.44,
    5.17,
)
FLOOD_RETURN_PERIODS_YEARS = (2, 5, 10, 25, 50, 100, 250, 500, 1000)


class ProbabilityBasis(StrEnum):
    RETURN_PERIOD = "return_period"
    ANNUAL_RATE = "annual_rate"
    CLIMATOLOGY = "climatology"
    SUSCEPTIBILITY = "susceptibility"
    RELATIVE_POTENTIAL = "relative_potential"


class AnnualizationMethod(StrEnum):
    HAZARD_CURVE = "hazard_curve"
    EVENT_CATALOG = "event_catalog"
    SINGLE_RP_PROXY = "single_rp_proxy"
    ANNUAL_RATE_PROXY = "annual_rate_proxy"
    SCENARIO_ONLY = "scenario_only"


class ResultKind(StrEnum):
    FULL_AAL = "full_aal"
    CATALOG_AAL = "catalog_aal"
    ANNUALIZED_PROXY = "annualized_proxy"
    SCENARIO_DAMAGE = "scenario_damage"


class CurveInterpolation(StrEnum):
    PIECEWISE_LINEAR_RATE = "piecewise_linear_rate"
    LOWER_STEP_RATE = "lower_step_rate"
    UPPER_STEP_RATE = "upper_step_rate"


class RareTailPolicy(StrEnum):
    TRUNCATE_AT_MIN_RATE = "truncate_at_min_rate"
    CONSTANT_TO_ZERO_RATE = "constant_to_zero_rate"


class FrequentTailPolicy(StrEnum):
    TRUNCATE_AT_MAX_RATE = "truncate_at_max_rate"
    LINEAR_TO_ZERO_AT_LIMIT = "linear_to_zero_at_limit"
    CONSTANT_TO_LIMIT = "constant_to_limit"


PROBABILISTIC_TOTAL_RESULT_KINDS = frozenset(
    {ResultKind.FULL_AAL, ResultKind.CATALOG_AAL}
)


@dataclass(frozen=True)
class HazardRiskContract:
    hazard_id: str
    display_name: str
    probability_basis: ProbabilityBasis
    annualization_method: AnnualizationMethod
    result_kind: ResultKind
    basis_label: str
    affected_stem: str
    return_period_years: float | None = None
    curve_interpolation: CurveInterpolation | None = None
    rare_tail_policy: RareTailPolicy | None = None
    frequent_tail_policy: FrequentTailPolicy | None = None
    sensitivity_rare_tail_policy: RareTailPolicy | None = None

    @property
    def probabilistic_total_eligible(self) -> bool:
        return self.result_kind in PROBABILISTIC_TOTAL_RESULT_KINDS


@dataclass(frozen=True)
class ValidationExposureContract:
    validation_hazard_id: str
    risk_hazard_id: str
    substation_artifact: str
    predictor_field: str
    predictor_unit: str
    predictor_basis: str
    predictor_description: str


@dataclass(frozen=True)
class LossCurveIntegral:
    aal_usd_per_year: float
    interior_usd_per_year: float
    rare_tail_usd_per_year: float
    frequent_tail_usd_per_year: float
    interpolation: CurveInterpolation
    rare_tail_policy: RareTailPolicy
    frequent_tail_policy: FrequentTailPolicy
    frequent_rate_limit_per_year: float | None


HAZARD_REGISTRY: dict[str, HazardRiskContract] = {
    "earthquake": HazardRiskContract(
        hazard_id="earthquake",
        display_name="Earthquake",
        probability_basis=ProbabilityBasis.ANNUAL_RATE,
        annualization_method=AnnualizationMethod.HAZARD_CURVE,
        result_kind=ResultKind.FULL_AAL,
        basis_label="USGS PGA annual exceedance curve, Vs30 760 m/s",
        affected_stem="earthquake",
        curve_interpolation=CurveInterpolation.PIECEWISE_LINEAR_RATE,
        rare_tail_policy=RareTailPolicy.CONSTANT_TO_ZERO_RATE,
        frequent_tail_policy=FrequentTailPolicy.TRUNCATE_AT_MAX_RATE,
        sensitivity_rare_tail_policy=RareTailPolicy.TRUNCATE_AT_MIN_RATE,
    ),
    "flood": HazardRiskContract(
        hazard_id="flood",
        display_name="Flood",
        probability_basis=ProbabilityBasis.RETURN_PERIOD,
        annualization_method=AnnualizationMethod.HAZARD_CURVE,
        result_kind=ResultKind.FULL_AAL,
        basis_label="Aqueduct 2 to 1,000 year unprotected flood depth curve",
        affected_stem="flood",
        curve_interpolation=CurveInterpolation.PIECEWISE_LINEAR_RATE,
        rare_tail_policy=RareTailPolicy.CONSTANT_TO_ZERO_RATE,
        frequent_tail_policy=FrequentTailPolicy.TRUNCATE_AT_MAX_RATE,
    ),
    "landslide": HazardRiskContract(
        hazard_id="landslide",
        display_name="Landslide",
        probability_basis=ProbabilityBasis.SUSCEPTIBILITY,
        annualization_method=AnnualizationMethod.SCENARIO_ONLY,
        result_kind=ResultKind.SCENARIO_DAMAGE,
        basis_label="USGS susceptibility",
        affected_stem="landslide",
    ),
    "wildfire": HazardRiskContract(
        hazard_id="wildfire",
        display_name="Wildfire",
        probability_basis=ProbabilityBasis.RELATIVE_POTENTIAL,
        annualization_method=AnnualizationMethod.SCENARIO_ONLY,
        result_kind=ResultKind.SCENARIO_DAMAGE,
        basis_label="USDA Wildfire Hazard Potential",
        affected_stem="wildfire",
    ),
    "lightning": HazardRiskContract(
        hazard_id="lightning",
        display_name="Lightning",
        probability_basis=ProbabilityBasis.CLIMATOLOGY,
        annualization_method=AnnualizationMethod.SCENARIO_ONLY,
        result_kind=ResultKind.SCENARIO_DAMAGE,
        basis_label="NASA LIS/OTD annual flash climatology",
        affected_stem="lightning",
    ),
    "wind": HazardRiskContract(
        hazard_id="wind",
        display_name="Wind",
        probability_basis=ProbabilityBasis.RETURN_PERIOD,
        annualization_method=AnnualizationMethod.SINGLE_RP_PROXY,
        result_kind=ResultKind.ANNUALIZED_PROXY,
        basis_label="100 year return period",
        affected_stem="wind",
        return_period_years=100.0,
    ),
    "hail": HazardRiskContract(
        hazard_id="hail",
        display_name="Hail",
        probability_basis=ProbabilityBasis.ANNUAL_RATE,
        annualization_method=AnnualizationMethod.ANNUAL_RATE_PROXY,
        result_kind=ResultKind.ANNUALIZED_PROXY,
        basis_label=(
            "annual rate with historical maximum from 1955 to 2024, "
            "line proxy uses mean sampled node rate and mean node maximum"
        ),
        affected_stem="hail",
    ),
    "tornado": HazardRiskContract(
        hazard_id="tornado",
        display_name="Tornado",
        probability_basis=ProbabilityBasis.ANNUAL_RATE,
        annualization_method=AnnualizationMethod.ANNUAL_RATE_PROXY,
        result_kind=ResultKind.ANNUALIZED_PROXY,
        basis_label="annual rate with historical maximum from 1996 to 2024",
        affected_stem="tornado",
    ),
    "fzg": HazardRiskContract(
        hazard_id="fzg",
        display_name="Freezing rain and wind",
        probability_basis=ProbabilityBasis.RETURN_PERIOD,
        annualization_method=AnnualizationMethod.SCENARIO_ONLY,
        result_kind=ResultKind.SCENARIO_DAMAGE,
        basis_label="SPIA field for a 50 year return period",
        affected_stem="fzg",
        return_period_years=50.0,
    ),
    "geomag": HazardRiskContract(
        hazard_id="geomag",
        display_name="Geomagnetic storm",
        probability_basis=ProbabilityBasis.RETURN_PERIOD,
        annualization_method=AnnualizationMethod.SINGLE_RP_PROXY,
        result_kind=ResultKind.ANNUALIZED_PROXY,
        basis_label="100 year return period",
        affected_stem="geomag_100yr",
        return_period_years=100.0,
    ),
    "geomag_250yr": HazardRiskContract(
        hazard_id="geomag_250yr",
        display_name="Geomagnetic storm",
        probability_basis=ProbabilityBasis.RETURN_PERIOD,
        annualization_method=AnnualizationMethod.SINGLE_RP_PROXY,
        result_kind=ResultKind.ANNUALIZED_PROXY,
        basis_label="250 year return period",
        affected_stem="geomag_250yr",
        return_period_years=250.0,
    ),
}


VALIDATION_EXPOSURE_REGISTRY: dict[str, ValidationExposureContract] = {
    "flood": ValidationExposureContract(
        validation_hazard_id="flood",
        risk_hazard_id="flood",
        substation_artifact="subs_flood.parquet",
        predictor_field="flood_depth_m",
        predictor_unit="m",
        predictor_basis="100 year return period",
        predictor_description=(
            "Unprotected Aqueduct river flood depth compatibility field"
        ),
    ),
    "fzg": ValidationExposureContract(
        validation_hazard_id="fzg",
        risk_hazard_id="fzg",
        substation_artifact="subs_fzg.parquet",
        predictor_field="R_50RP",
        predictor_unit="cm",
        predictor_basis="50 year return period",
        predictor_description=(
            "State-level equivalent radial ice accumulation used for exposure "
            "validation. MHTran damage uses the compound SPI field"
        ),
    ),
    "hail": ValidationExposureContract(
        validation_hazard_id="hail",
        risk_hazard_id="hail",
        substation_artifact="subs_hail.parquet",
        predictor_field="hail_rate",
        predictor_unit="events_per_year",
        predictor_basis="1955 to 2024 annual climatology",
        predictor_description="Annual hail event rate on the processed 10 km grid",
    ),
    "landslide": ValidationExposureContract(
        validation_hazard_id="landslide",
        risk_hazard_id="landslide",
        substation_artifact="subs_landslide.parquet",
        predictor_field="ls_susc",
        predictor_unit="susceptible_10m_cells_per_90m_cell",
        predictor_basis="USGS slope-relief susceptibility",
        predictor_description=(
            "Mean of the n10 and lw counts of susceptible 10 m cells within "
            "each 90 m cell. Values range from 0 to 81"
        ),
    ),
    "lightning": ValidationExposureContract(
        validation_hazard_id="lightning",
        risk_hazard_id="lightning",
        substation_artifact="subs_lightning.parquet",
        predictor_field="ltng_rate",
        predictor_unit="flashes_per_km2_per_year",
        predictor_basis="NASA LIS/OTD annual climatology",
        predictor_description="Annual lightning flash density",
    ),
    "seismic": ValidationExposureContract(
        validation_hazard_id="seismic",
        risk_hazard_id="earthquake",
        substation_artifact="subs_seismic.parquet",
        predictor_field="pga_475",
        predictor_unit="g",
        predictor_basis="475 year return period",
        predictor_description=(
            "USGS peak ground acceleration compatibility field. MHTran risk "
            "uses the complete annual exceedance curve"
        ),
    ),
    "tornado": ValidationExposureContract(
        validation_hazard_id="tornado",
        risk_hazard_id="tornado",
        substation_artifact="subs_tornado.parquet",
        predictor_field="annual_hit_rate",
        predictor_unit="hits_per_year",
        predictor_basis="1996 to 2024 observed track catalog",
        predictor_description="Annual spatial intersection rate for tornado tracks",
    ),
    "wildfire": ValidationExposureContract(
        validation_hazard_id="wildfire",
        risk_hazard_id="wildfire",
        substation_artifact="subs_wildfire.parquet",
        predictor_field="whp_cnt",
        predictor_unit="continuous_integer_index",
        predictor_basis="USDA Wildfire Hazard Potential 2023",
        predictor_description=(
            "Relative wildfire potential index with non-burnable land and "
            "water excluded"
        ),
    ),
    "wind": ValidationExposureContract(
        validation_hazard_id="wind",
        risk_hazard_id="wind",
        substation_artifact="subs_wind.parquet",
        predictor_field="pe_5pct_maxwind",
        predictor_unit="knots",
        predictor_basis="5 percent annual exceedance probability",
        predictor_description=(
            "Provider supplied county table derived from Bloemendaal modeling. "
            "1 minute sustained wind in knots, used for exposure validation. "
            "Source version, annual basis, and NA meaning remain unconfirmed. "
            "Coordinates identify county centroids weighted by population. "
            "MHTran damage uses the 1 percent field converted to m/s without "
            "changing the averaging interval"
        ),
    ),
}


def validate_hazard_registry(
    registry: dict[str, HazardRiskContract],
) -> None:
    if not registry:
        raise ValueError("hazard registry must not be empty")

    expected_result = {
        AnnualizationMethod.HAZARD_CURVE: ResultKind.FULL_AAL,
        AnnualizationMethod.EVENT_CATALOG: ResultKind.CATALOG_AAL,
        AnnualizationMethod.SINGLE_RP_PROXY: ResultKind.ANNUALIZED_PROXY,
        AnnualizationMethod.ANNUAL_RATE_PROXY: ResultKind.ANNUALIZED_PROXY,
        AnnualizationMethod.SCENARIO_ONLY: ResultKind.SCENARIO_DAMAGE,
    }
    for registry_key, contract in registry.items():
        if registry_key != contract.hazard_id:
            raise ValueError(
                f"hazard registry key {registry_key} does not match "
                f"hazard ID {contract.hazard_id}"
            )
        if not contract.display_name.strip():
            raise ValueError(f"{registry_key} display name must not be empty")
        if not contract.basis_label.strip():
            raise ValueError(f"{registry_key} basis label must not be empty")
        if not contract.affected_stem.strip():
            raise ValueError(f"{registry_key} affected stem must not be empty")
        required_result = expected_result[contract.annualization_method]
        if contract.result_kind != required_result:
            raise ValueError(
                f"{registry_key} method {contract.annualization_method.value} "
                f"requires result kind {required_result.value}, got "
                f"{contract.result_kind.value}"
            )
        if contract.annualization_method == AnnualizationMethod.SINGLE_RP_PROXY:
            if (
                contract.return_period_years is None
                or not math.isfinite(contract.return_period_years)
                or contract.return_period_years <= 0
            ):
                raise ValueError(
                    f"{registry_key} return period proxy requires a positive "
                    "return period in years"
                )
        curve_policies = (
            contract.curve_interpolation,
            contract.rare_tail_policy,
            contract.frequent_tail_policy,
        )
        if contract.annualization_method == AnnualizationMethod.HAZARD_CURVE:
            if any(policy is None for policy in curve_policies):
                raise ValueError(
                    f"{registry_key} hazard curve requires interpolation and "
                    "both tail policies"
                )
            if (
                contract.sensitivity_rare_tail_policy
                == contract.rare_tail_policy
            ):
                raise ValueError(
                    f"{registry_key} rare tail sensitivity must differ from "
                    "the canonical policy"
                )
        elif any(policy is not None for policy in curve_policies) or (
            contract.sensitivity_rare_tail_policy is not None
        ):
            raise ValueError(
                f"{registry_key} curve policies require hazard curve annualization"
            )


def validate_validation_exposure_registry(
    registry: dict[str, ValidationExposureContract],
    risk_registry: dict[str, HazardRiskContract],
) -> None:
    if not registry:
        raise ValueError("validation exposure registry must not be empty")

    for registry_key, contract in registry.items():
        if registry_key != contract.validation_hazard_id:
            raise ValueError(
                f"validation registry key {registry_key} does not match "
                f"validation hazard ID {contract.validation_hazard_id}"
            )
        if contract.risk_hazard_id not in risk_registry:
            raise ValueError(
                f"{registry_key} references unknown risk hazard ID "
                f"{contract.risk_hazard_id}"
            )
        if (
            not contract.substation_artifact.endswith(".parquet")
            or "/" in contract.substation_artifact
            or "\\" in contract.substation_artifact
        ):
            raise ValueError(
                f"{registry_key} substation artifact must be a parquet filename"
            )
        required_text = {
            "predictor field": contract.predictor_field,
            "predictor unit": contract.predictor_unit,
            "predictor basis": contract.predictor_basis,
            "predictor description": contract.predictor_description,
        }
        for label, value in required_text.items():
            if not value.strip():
                raise ValueError(f"{registry_key} {label} must not be empty")


validate_hazard_registry(HAZARD_REGISTRY)
validate_validation_exposure_registry(
    VALIDATION_EXPOSURE_REGISTRY,
    HAZARD_REGISTRY,
)


def get_hazard_contract(hazard_id: str) -> HazardRiskContract:
    try:
        return HAZARD_REGISTRY[hazard_id]
    except KeyError as error:
        raise ValueError(f"unknown hazard ID: {hazard_id}") from error


def aal_to_edd(aal_usd_per_year: float) -> float:
    _validate_nonnegative_finite(aal_usd_per_year, "AAL in USD per year")
    return aal_usd_per_year / DAYS_PER_YEAR


def annualize_catalog_loss(
    total_catalog_loss_usd: float,
    complete_catalog_years: float,
) -> float:
    _validate_nonnegative_finite(total_catalog_loss_usd, "catalog loss in USD")
    _validate_positive_finite(complete_catalog_years, "complete catalog years")
    return total_catalog_loss_usd / complete_catalog_years


def annualize_return_period_proxy(
    conditional_damage_usd: float,
    return_period_years: float,
) -> float:
    _validate_nonnegative_finite(conditional_damage_usd, "conditional damage in USD")
    annual_rate = return_period_to_annual_exceedance_rate(return_period_years)
    return conditional_damage_usd * annual_rate


def annualize_rate_proxy(
    conditional_damage_usd: float,
    annual_rate: float,
) -> float:
    _validate_nonnegative_finite(conditional_damage_usd, "conditional damage in USD")
    _validate_nonnegative_finite(annual_rate, "annual rate")
    return conditional_damage_usd * annual_rate


def return_period_to_annual_exceedance_rate(
    return_period_years: float,
) -> float:
    """Convert a return period in years to exceedance rate per year."""
    _validate_positive_finite(return_period_years, "return period in years")
    return 1.0 / return_period_years


def poisson_exceedance_probability(
    annual_rate_per_year: float,
    time_span_years: float,
) -> float:
    """Convert a Poisson annual rate to probability over a time span."""
    _validate_nonnegative_finite(annual_rate_per_year, "annual rate per year")
    _validate_positive_finite(time_span_years, "time span in years")
    return -math.expm1(-annual_rate_per_year * time_span_years)


def poisson_probability_to_annual_rate(
    exceedance_probability: float,
    time_span_years: float,
) -> float:
    """Convert a Poisson exceedance probability to annual rate."""
    if (
        not math.isfinite(exceedance_probability)
        or exceedance_probability < 0
        or exceedance_probability >= 1
    ):
        raise ValueError(
            "exceedance probability must be finite and in [0, 1), got "
            f"{exceedance_probability}"
        )
    _validate_positive_finite(time_span_years, "time span in years")
    return -math.log1p(-exceedance_probability) / time_span_years


def earthquake_pga_rate_column(pga_g: float) -> str:
    """Canonical point-asset annual exceedance rate column for a PGA level."""
    return (
        "pga_exceedance_rate_at_"
        f"{_decimal_token(pga_g, 'PGA in g')}_g_per_year"
    )


def earthquake_line_rate_column(pga_g: float) -> str:
    """Canonical mean-node annual exceedance rate column for a line."""
    return (
        "mean_node_pga_exceedance_rate_at_"
        f"{_decimal_token(pga_g, 'PGA in g')}_g_per_year"
    )


def flood_depth_column(return_period_years: int) -> str:
    """Canonical point-asset flood depth column for a return period."""
    period = _integer_return_period(return_period_years)
    return f"flood_depth_rp_{period}_m"


def flood_line_depth_column(return_period_years: int) -> str:
    """Canonical mean-node flood depth column for a line."""
    period = _integer_return_period(return_period_years)
    return f"mean_node_flood_depth_rp_{period}_m"


def integrate_loss_curve(
    annual_exceedance_rates_per_year: Sequence[float],
    conditional_losses_usd: Sequence[float],
    *,
    interpolation: CurveInterpolation,
    rare_tail_policy: RareTailPolicy,
    frequent_tail_policy: FrequentTailPolicy,
    frequent_rate_limit_per_year: float | None = None,
) -> LossCurveIntegral:
    """Integrate conditional loss against annual exceedance rate.

    Every interpolation and tail choice is required. The function sorts paired
    observations by rate, then requires loss to decline as rate increases.
    """
    rates, losses = _validated_loss_curve(
        annual_exceedance_rates_per_year,
        conditional_losses_usd,
    )
    interpolation = CurveInterpolation(interpolation)
    rare_tail_policy = RareTailPolicy(rare_tail_policy)
    frequent_tail_policy = FrequentTailPolicy(frequent_tail_policy)

    interior_terms = []
    for index in range(len(rates) - 1):
        width = rates[index + 1] - rates[index]
        if interpolation == CurveInterpolation.PIECEWISE_LINEAR_RATE:
            height = (losses[index] + losses[index + 1]) / 2.0
        elif interpolation == CurveInterpolation.LOWER_STEP_RATE:
            height = losses[index + 1]
        else:
            height = losses[index]
        interior_terms.append(width * height)
    interior = math.fsum(interior_terms)

    if rare_tail_policy == RareTailPolicy.CONSTANT_TO_ZERO_RATE:
        rare_tail = rates[0] * losses[0]
    else:
        rare_tail = 0.0

    if frequent_tail_policy == FrequentTailPolicy.TRUNCATE_AT_MAX_RATE:
        if frequent_rate_limit_per_year is not None:
            raise ValueError(
                "frequent rate limit is only valid for a nontruncated frequent tail"
            )
        frequent_tail = 0.0
    else:
        if frequent_rate_limit_per_year is None:
            raise ValueError(
                "frequent rate limit is required for a nontruncated frequent tail"
            )
        frequent_rate_limit_per_year = float(frequent_rate_limit_per_year)
        _validate_positive_finite(
            frequent_rate_limit_per_year,
            "frequent rate limit per year",
        )
        if frequent_rate_limit_per_year <= rates[-1]:
            raise ValueError(
                "frequent rate limit must exceed the largest observed rate"
            )
        frequent_width = frequent_rate_limit_per_year - rates[-1]
        if frequent_tail_policy == FrequentTailPolicy.LINEAR_TO_ZERO_AT_LIMIT:
            frequent_tail = frequent_width * losses[-1] / 2.0
        else:
            frequent_tail = frequent_width * losses[-1]

    aal = math.fsum((interior, rare_tail, frequent_tail))
    return LossCurveIntegral(
        aal_usd_per_year=aal,
        interior_usd_per_year=interior,
        rare_tail_usd_per_year=rare_tail,
        frequent_tail_usd_per_year=frequent_tail,
        interpolation=interpolation,
        rare_tail_policy=rare_tail_policy,
        frequent_tail_policy=frequent_tail_policy,
        frequent_rate_limit_per_year=frequent_rate_limit_per_year,
    )


def risk_contract_manifest() -> dict[str, object]:
    hazards = {}
    for hazard_id, contract in HAZARD_REGISTRY.items():
        payload = asdict(contract)
        payload["probabilistic_total_eligible"] = (
            contract.probabilistic_total_eligible
        )
        hazards[hazard_id] = payload
    return {
        "schema_version": RISK_CONTRACT_VERSION,
        "days_per_year": DAYS_PER_YEAR,
        "missing_intensity_policy": "propagate_null",
        "damage_aggregation": "sum_available_assets_with_coverage",
        "missing_annual_rate_policy": "propagate_null",
        "invalid_annual_rate_policy": "reject_non_numeric_non_finite_or_negative",
        "annualized_proxy_aggregation": "sum_available_assets_with_coverage",
        "hazards": hazards,
    }


def validation_contract_manifest() -> dict[str, object]:
    hazards = {}
    for validation_id, exposure in VALIDATION_EXPOSURE_REGISTRY.items():
        risk = HAZARD_REGISTRY[exposure.risk_hazard_id]
        hazards[validation_id] = {
            **asdict(exposure),
            "display_name": risk.display_name,
            "predictor_role": "validation_exposure_not_loss",
            "risk_probability_basis": risk.probability_basis.value,
            "risk_annualization_method": risk.annualization_method.value,
            "risk_result_kind": risk.result_kind.value,
            "risk_probabilistic_total_eligible": (
                risk.probabilistic_total_eligible
            ),
        }
    return {
        "schema_version": VALIDATION_CONTRACT_VERSION,
        "risk_contract_version": RISK_CONTRACT_VERSION,
        "contract_kind": "mhtran_validation_exposure",
        "required_substation_fields": ["lon", "lat"],
        "consumer_rules": {
            "missing_predictor": "exclude_not_zero",
            "cross_hazard_combination": (
                "rank_within_hazard_before_composition"
            ),
            "loss_interpretation": "predictors_are_not_annualized_loss",
        },
        "hazards": hazards,
    }


def normalize_legacy_loss_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with legacy EAL, EAD, and unitless EDD names migrated."""
    rename = {}
    for column in frame.columns:
        canonical = _canonical_loss_column(str(column))
        if canonical != column:
            if canonical in frame.columns or canonical in rename.values():
                raise ValueError(
                    f"legacy loss column {column} conflicts with {canonical}"
                )
            rename[column] = canonical
    return frame.rename(columns=rename).copy()


def _canonical_loss_column(column: str) -> str:
    if column.endswith("_usd_per_year") or column.endswith("_usd_per_day"):
        return column
    scalar_patterns = (
        (r"^(sub|line)_eal$", r"\1_aal_usd_per_year"),
        (r"^(sub|line)_(?:ead|edd)$", r"\1_edd_usd_per_day"),
        (
            r"^(sub|line)_(?:ead|edd)_(failed|exposed|nominal)$",
            r"\1_edd_\2_usd_per_day",
        ),
        (r"^total_(?:ead|edd)_sigma$", "total_edd_sigma_usd_per_day"),
        (r"^eal_(.+)$", r"aal_\1_usd_per_year"),
        (r"^(?:ead|edd)_(.+)$", r"edd_\1_usd_per_day"),
    )
    for pattern, replacement in scalar_patterns:
        if re.match(pattern, column):
            return re.sub(pattern, replacement, column)
    return column


def _decimal_token(value: float, label: str) -> str:
    _validate_positive_finite(value, label)
    return format(value, ".12g").replace(".", "p")


def _integer_return_period(value: int) -> int:
    numeric = float(value)
    _validate_positive_finite(numeric, "return period in years")
    if not numeric.is_integer():
        raise ValueError(f"return period must be a whole number, got {value}")
    return int(numeric)


def _validate_nonnegative_finite(value: float, label: str) -> None:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{label} must be finite and nonnegative, got {value}")


def _validate_positive_finite(value: float, label: str) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be finite and positive, got {value}")


def _validated_loss_curve(
    annual_exceedance_rates_per_year: Sequence[float],
    conditional_losses_usd: Sequence[float],
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    if len(annual_exceedance_rates_per_year) != len(conditional_losses_usd):
        raise ValueError("loss curve rates and losses must have equal lengths")
    if len(annual_exceedance_rates_per_year) < 2:
        raise ValueError("loss curve requires at least two points")

    pairs = []
    for rate, loss in zip(
        annual_exceedance_rates_per_year,
        conditional_losses_usd,
        strict=True,
    ):
        rate_value = float(rate)
        loss_value = float(loss)
        _validate_nonnegative_finite(rate_value, "annual exceedance rate per year")
        _validate_nonnegative_finite(loss_value, "conditional loss in USD")
        pairs.append((rate_value, loss_value))
    pairs.sort(key=lambda item: item[0])

    rates = tuple(item[0] for item in pairs)
    losses = tuple(item[1] for item in pairs)
    for index in range(1, len(rates)):
        if rates[index] == rates[index - 1]:
            raise ValueError("loss curve annual exceedance rates must be unique")
        if losses[index] > losses[index - 1]:
            raise ValueError(
                "conditional loss must not increase with annual exceedance rate"
            )
    return rates, losses
