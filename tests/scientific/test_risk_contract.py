# Role: verify the probability and annualization contract
# Author: Dennies Bor
# Description: tests canonical units, classifications, numerical domains, and
#              explicit migration of legacy loss columns.

from __future__ import annotations

import json

import pandas as pd
import pytest

from utils.risk import DAYS_PER_YEAR
from utils.risk import HAZARD_REGISTRY
from utils.risk import AnnualizationMethod
from utils.risk import CurveInterpolation
from utils.risk import FrequentTailPolicy
from utils.risk import HazardRiskContract
from utils.risk import ProbabilityBasis
from utils.risk import RareTailPolicy
from utils.risk import ResultKind
from utils.risk import aal_to_edd
from utils.risk import annualize_catalog_loss
from utils.risk import annualize_rate_proxy
from utils.risk import annualize_return_period_proxy
from utils.risk import integrate_loss_curve
from utils.risk import normalize_legacy_loss_columns
from utils.risk import poisson_exceedance_probability
from utils.risk import poisson_probability_to_annual_rate
from utils.risk import return_period_to_annual_exceedance_rate
from utils.risk import risk_contract_manifest
from utils.risk import validate_hazard_registry


def test_mean_gregorian_year_is_the_only_daily_conversion_constant() -> None:
    assert DAYS_PER_YEAR == 365.2425
    assert aal_to_edd(DAYS_PER_YEAR) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("function", "arguments"),
    (
        (aal_to_edd, (-1.0,)),
        (aal_to_edd, (float("nan"),)),
        (annualize_catalog_loss, (10.0, 0.0)),
        (annualize_catalog_loss, (10.0, float("inf"))),
        (annualize_return_period_proxy, (10.0, 0.0)),
        (annualize_rate_proxy, (10.0, -0.1)),
        (return_period_to_annual_exceedance_rate, (0.0,)),
        (poisson_exceedance_probability, (-0.1, 1.0)),
        (poisson_exceedance_probability, (0.1, 0.0)),
        (poisson_probability_to_annual_rate, (1.0, 50.0)),
    ),
)
def test_annualization_rejects_invalid_domains(function, arguments) -> None:
    with pytest.raises(ValueError):
        function(*arguments)


def test_catalog_annualization_uses_declared_complete_coverage() -> None:
    assert annualize_catalog_loss(900.0, 4.5) == pytest.approx(200.0)


def test_proxy_formulas_remain_separate_from_aal() -> None:
    assert annualize_return_period_proxy(10_000.0, 100.0) == pytest.approx(100.0)
    assert annualize_rate_proxy(10_000.0, 0.02) == pytest.approx(200.0)


def test_return_period_and_poisson_conversions_distinguish_rate_from_probability(
) -> None:
    annual_rate = poisson_probability_to_annual_rate(0.10, 50.0)

    assert 1.0 / annual_rate == pytest.approx(474.56, rel=1e-4)
    assert poisson_exceedance_probability(annual_rate, 50.0) == pytest.approx(0.10)
    assert return_period_to_annual_exceedance_rate(100.0) == pytest.approx(0.01)


def test_fema_flood_example_is_reproduced_by_named_curve_policies() -> None:
    return_periods = (10.0, 25.0, 50.0, 100.0, 500.0)
    losses = (1.0, 3.0, 9.0, 14.0, 85.0)
    rates = tuple(
        return_period_to_annual_exceedance_rate(period)
        for period in return_periods
    )

    result = integrate_loss_curve(
        rates,
        losses,
        interpolation=CurveInterpolation.PIECEWISE_LINEAR_RATE,
        rare_tail_policy=RareTailPolicy.CONSTANT_TO_ZERO_RATE,
        frequent_tail_policy=FrequentTailPolicy.TRUNCATE_AT_MAX_RATE,
    )

    assert result.aal_usd_per_year == pytest.approx(0.921)
    assert result.interior_usd_per_year == pytest.approx(0.751)
    assert result.rare_tail_usd_per_year == pytest.approx(0.170)
    assert result.frequent_tail_usd_per_year == 0.0


def test_earthquake_rare_tail_policy_has_explicit_sensitivity() -> None:
    return_periods = (475.0, 975.0, 2475.0, 10_000.0)
    losses = (10.0, 40.0, 80.0, 100.0)
    rates = tuple(
        return_period_to_annual_exceedance_rate(period)
        for period in return_periods
    )
    truncated = integrate_loss_curve(
        rates,
        losses,
        interpolation=CurveInterpolation.PIECEWISE_LINEAR_RATE,
        rare_tail_policy=RareTailPolicy.TRUNCATE_AT_MIN_RATE,
        frequent_tail_policy=FrequentTailPolicy.TRUNCATE_AT_MAX_RATE,
    )
    constant = integrate_loss_curve(
        rates,
        losses,
        interpolation=CurveInterpolation.PIECEWISE_LINEAR_RATE,
        rare_tail_policy=RareTailPolicy.CONSTANT_TO_ZERO_RATE,
        frequent_tail_policy=FrequentTailPolicy.TRUNCATE_AT_MAX_RATE,
    )

    assert constant.aal_usd_per_year - truncated.aal_usd_per_year == pytest.approx(
        100.0 / 10_000.0
    )


def test_step_interpolations_bound_linear_curve_interior() -> None:
    arguments = {
        "annual_exceedance_rates_per_year": (0.001, 0.01, 0.1),
        "conditional_losses_usd": (100.0, 50.0, 0.0),
        "rare_tail_policy": RareTailPolicy.TRUNCATE_AT_MIN_RATE,
        "frequent_tail_policy": FrequentTailPolicy.TRUNCATE_AT_MAX_RATE,
    }

    lower = integrate_loss_curve(
        **arguments,
        interpolation=CurveInterpolation.LOWER_STEP_RATE,
    )
    linear = integrate_loss_curve(
        **arguments,
        interpolation=CurveInterpolation.PIECEWISE_LINEAR_RATE,
    )
    upper = integrate_loss_curve(
        **arguments,
        interpolation=CurveInterpolation.UPPER_STEP_RATE,
    )

    assert lower.aal_usd_per_year < linear.aal_usd_per_year
    assert linear.aal_usd_per_year < upper.aal_usd_per_year


def test_frequent_tail_requires_an_explicit_rate_limit() -> None:
    with pytest.raises(ValueError, match="frequent rate limit is required"):
        integrate_loss_curve(
            (0.01, 0.1),
            (100.0, 20.0),
            interpolation=CurveInterpolation.PIECEWISE_LINEAR_RATE,
            rare_tail_policy=RareTailPolicy.TRUNCATE_AT_MIN_RATE,
            frequent_tail_policy=FrequentTailPolicy.LINEAR_TO_ZERO_AT_LIMIT,
        )


def test_frequent_tail_policies_report_limit_and_contribution() -> None:
    arguments = {
        "annual_exceedance_rates_per_year": (0.01, 0.1),
        "conditional_losses_usd": (100.0, 20.0),
        "interpolation": CurveInterpolation.PIECEWISE_LINEAR_RATE,
        "rare_tail_policy": RareTailPolicy.TRUNCATE_AT_MIN_RATE,
        "frequent_rate_limit_per_year": 1.0,
    }

    linear = integrate_loss_curve(
        **arguments,
        frequent_tail_policy=FrequentTailPolicy.LINEAR_TO_ZERO_AT_LIMIT,
    )
    constant = integrate_loss_curve(
        **arguments,
        frequent_tail_policy=FrequentTailPolicy.CONSTANT_TO_LIMIT,
    )

    assert linear.frequent_tail_usd_per_year == pytest.approx(9.0)
    assert constant.frequent_tail_usd_per_year == pytest.approx(18.0)
    assert linear.frequent_rate_limit_per_year == 1.0


@pytest.mark.parametrize(
    ("rates", "losses", "message"),
    (
        ((0.01,), (10.0,), "at least two"),
        ((0.01, 0.01), (10.0, 10.0), "must be unique"),
        ((0.01, 0.1), (10.0, 20.0), "must not increase"),
        ((0.01, 0.1), (10.0,), "equal lengths"),
    ),
)
def test_loss_curve_rejects_invalid_shapes(rates, losses, message) -> None:
    with pytest.raises(ValueError, match=message):
        integrate_loss_curve(
            rates,
            losses,
            interpolation=CurveInterpolation.PIECEWISE_LINEAR_RATE,
            rare_tail_policy=RareTailPolicy.TRUNCATE_AT_MIN_RATE,
            frequent_tail_policy=FrequentTailPolicy.TRUNCATE_AT_MAX_RATE,
        )


def test_curve_hazards_are_probabilistic_total_eligible() -> None:
    eligible = {
        hazard
        for hazard, contract in HAZARD_REGISTRY.items()
        if contract.probabilistic_total_eligible
    }

    assert eligible == {"earthquake", "flood"}
    for hazard in eligible:
        contract = HAZARD_REGISTRY[hazard]
        assert contract.result_kind == ResultKind.FULL_AAL
        assert contract.annualization_method == AnnualizationMethod.HAZARD_CURVE
        assert contract.curve_interpolation is not None
        assert contract.rare_tail_policy is not None
        assert contract.frequent_tail_policy is not None
    for hazard in ("fzg", "lightning", "wildfire", "landslide"):
        assert HAZARD_REGISTRY[hazard].result_kind == ResultKind.SCENARIO_DAMAGE


def test_contract_manifest_is_serializable_and_records_eligibility() -> None:
    manifest = risk_contract_manifest()
    encoded = json.dumps(manifest)

    assert '"schema_version": "2.2.0"' in encoded
    assert manifest["missing_intensity_policy"] == "propagate_null"
    assert manifest["damage_aggregation"] == "sum_available_assets_with_coverage"
    assert manifest["missing_annual_rate_policy"] == "propagate_null"
    assert manifest["invalid_annual_rate_policy"] == "reject_non_numeric_non_finite_or_negative"
    assert manifest["annualized_proxy_aggregation"] == "sum_available_assets_with_coverage"
    assert '"days_per_year": 365.2425' in encoded
    eligible = {
        hazard
        for hazard, item in manifest["hazards"].items()
        if item["probabilistic_total_eligible"]
    }
    assert eligible == {"earthquake", "flood"}


def test_legacy_loss_names_are_migrated_only_by_explicit_reader() -> None:
    legacy = pd.DataFrame(
        {
            "hazard": ["flood"],
            "sub_eal": [365.2425],
            "sub_ead_failed": [1.0],
            "edd_flood": [1.0],
        }
    )

    migrated = normalize_legacy_loss_columns(legacy)

    assert list(migrated.columns) == [
        "hazard",
        "sub_aal_usd_per_year",
        "sub_edd_failed_usd_per_day",
        "edd_flood_usd_per_day",
    ]
    assert list(legacy.columns) == [
        "hazard",
        "sub_eal",
        "sub_ead_failed",
        "edd_flood",
    ]


def test_legacy_reader_rejects_collision_with_canonical_column() -> None:
    frame = pd.DataFrame(
        {
            "sub_ead": [1.0],
            "sub_edd_usd_per_day": [1.0],
        }
    )

    with pytest.raises(ValueError, match="conflicts"):
        normalize_legacy_loss_columns(frame)


def test_legacy_reader_leaves_canonical_names_unchanged() -> None:
    canonical = pd.DataFrame(
        {
            "aal_flood_usd_per_year": [1.0],
            "edd_flood_usd_per_day": [2.0],
        }
    )

    migrated = normalize_legacy_loss_columns(canonical)

    assert list(migrated.columns) == list(canonical.columns)


def test_registry_rejects_inconsistent_method_and_result_kind() -> None:
    invalid = HazardRiskContract(
        hazard_id="test",
        display_name="Test",
        probability_basis=ProbabilityBasis.RETURN_PERIOD,
        annualization_method=AnnualizationMethod.HAZARD_CURVE,
        result_kind=ResultKind.SCENARIO_DAMAGE,
        basis_label="test basis",
        affected_stem="test",
    )

    with pytest.raises(ValueError, match="requires result kind full_aal"):
        validate_hazard_registry({"test": invalid})
