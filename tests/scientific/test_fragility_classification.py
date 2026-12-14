# Role: verify evidence classification in the fragility producer
# Author: Dennies Bor
# Description: uses compact asset tables to keep scenario damage and annualized
#              proxies outside canonical AAL and EDD fields.

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import scripts.fragility as fragility
from utils import DAYS_PER_YEAR
from utils import HAZARD_CONFIG


def _curve_frame(
    hazard: str,
    *,
    values: np.ndarray,
) -> pd.DataFrame:
    config = HAZARD_CONFIG[hazard]
    data = {
        column: [value]
        for (column, _), value in zip(
            config["sub_curve_points"],
            values,
            strict=True,
        )
    }
    return pd.DataFrame(
        {
            f"edr_{hazard}": [0.5],
            "asset_class": ["sub_hv"],
            "replacement_cost_usd": [950_000.0],
            **data,
        }
    )


def test_earthquake_curve_produces_aal_and_rare_tail_sensitivity() -> None:
    config = HAZARD_CONFIG["earthquake"]
    rates = np.geomspace(1.0, 1e-8, len(config["sub_curve_points"]))
    frame = _curve_frame("earthquake", values=rates)

    damage, proxy, aal, edd = fragility._add_loss_columns(
        frame,
        "earthquake",
        config,
    )

    sensitivity = "aal_earthquake_sensitivity_usd_per_year"
    assert frame.loc[0, damage] == pytest.approx(475_000.0)
    assert pd.isna(frame.loc[0, proxy])
    assert frame.loc[0, aal] > 0
    assert frame.loc[0, edd] == pytest.approx(
        frame.loc[0, aal] / DAYS_PER_YEAR
    )
    assert 0 < frame.loc[0, sensitivity] < frame.loc[0, aal]


def test_flood_curve_produces_unprotected_aal() -> None:
    config = HAZARD_CONFIG["flood"]
    depths = np.linspace(0.0, 4.0, len(config["sub_curve_points"]))
    frame = _curve_frame("flood", values=depths)

    _, proxy, aal, edd = fragility._add_loss_columns(
        frame,
        "flood",
        config,
    )

    assert pd.isna(frame.loc[0, proxy])
    assert frame.loc[0, aal] > 0
    assert frame.loc[0, edd] == pytest.approx(
        frame.loc[0, aal] / DAYS_PER_YEAR
    )
    assert pd.isna(frame.loc[0, "aal_flood_sensitivity_usd_per_year"])


def test_missing_curve_evidence_remains_null() -> None:
    config = HAZARD_CONFIG["earthquake"]
    rates = np.geomspace(1.0, 1e-8, len(config["sub_curve_points"]))
    rates[3] = np.nan
    frame = _curve_frame("earthquake", values=rates)

    _, _, aal, edd = fragility._add_loss_columns(
        frame,
        "earthquake",
        config,
    )

    assert pd.isna(frame.loc[0, aal])
    assert pd.isna(frame.loc[0, edd])


def test_stale_curve_schema_is_rejected() -> None:
    frame = pd.DataFrame(
        {
            "edr_earthquake": [0.5],
            "asset_class": ["sub_hv"],
            "replacement_cost_usd": [950_000.0],
        }
    )

    with pytest.raises(ValueError, match="missing curve columns"):
        fragility._add_loss_columns(
            frame,
            "earthquake",
            HAZARD_CONFIG["earthquake"],
        )


def test_scenario_result_has_no_annualized_proxy() -> None:
    frame = pd.DataFrame(
        {
            "edr_fzg": [0.25],
            "replacement_cost_usd": [400_000.0],
        }
    )

    damage, proxy, aal, edd = fragility._add_loss_columns(
        frame,
        "fzg",
        HAZARD_CONFIG["fzg"],
    )

    assert frame.loc[0, damage] == pytest.approx(100_000.0)
    assert pd.isna(frame.loc[0, proxy])
    assert pd.isna(frame.loc[0, aal])
    assert pd.isna(frame.loc[0, edd])


def test_rate_result_uses_rate_but_remains_a_proxy() -> None:
    frame = pd.DataFrame(
        {
            "edr_hail": [0.1],
            "replacement_cost_usd": [1_000_000.0],
            "hail_rate": [0.2],
        }
    )

    _, proxy, aal, edd = fragility._add_loss_columns(
        frame,
        "hail",
        HAZARD_CONFIG["hail"],
    )

    assert frame.loc[0, proxy] == pytest.approx(20_000.0)
    assert pd.isna(frame.loc[0, aal])
    assert pd.isna(frame.loc[0, edd])


def test_rate_proxy_rejects_negative_annual_rate() -> None:
    frame = pd.DataFrame(
        {
            "edr_hail": [0.1],
            "replacement_cost_usd": [1_000_000.0],
            "hail_rate": [-0.2],
        }
    )

    with pytest.raises(ValueError, match="invalid annual rates"):
        fragility._add_loss_columns(
            frame,
            "hail",
            HAZARD_CONFIG["hail"],
        )


@pytest.mark.parametrize("hazard", ["hail", "tornado"])
@pytest.mark.parametrize("scope", ["sub", "line"])
@pytest.mark.parametrize("missing", [None, np.nan, pd.NA])
def test_unknown_rate_preserves_damage_but_withholds_proxy(hazard, scope, missing) -> None:
    config = HAZARD_CONFIG[hazard]
    frame = pd.DataFrame({
        f"edr_{hazard}": [0.5, 0.0, 0.5, 0.5],
        "replacement_cost_usd": [100.0] * 4,
        config["rate_col"][scope]: [missing, missing, 0.0, 0.2],
    })

    damage, proxy, aal, edd = fragility._add_loss_columns(frame, hazard, config, scope=scope)

    assert frame[damage].tolist() == [50.0, 0.0, 50.0, 50.0]
    assert frame[proxy].iloc[:2].isna().all()
    assert frame[proxy].iloc[2:].tolist() == [0.0, 10.0]
    assert frame[[aal, edd]].isna().all().all()
    assert fragility._metric_coverage(frame, proxy) == (0.5, 2.0)


@pytest.mark.parametrize("bad_rate", ["", "unknown", "NaN", np.inf, -np.inf, -0.1, True])
def test_invalid_rate_is_rejected_even_when_damage_is_missing(bad_rate) -> None:
    frame = pd.DataFrame({
        "edr_hail": [np.nan],
        "replacement_cost_usd": [100.0],
        "hail_rate_mean": [bad_rate],
    })
    with pytest.raises(ValueError, match="hail line input has 1 invalid annual rates"):
        fragility._add_loss_columns(frame, "hail", HAZARD_CONFIG["hail"], scope="line")


def test_hail_line_proxy_requires_mean_node_rate_without_fallback() -> None:
    frame = pd.DataFrame({
        "edr_hail": [0.5],
        "replacement_cost_usd": [100.0],
        "hail_rate": [0.9],
        "hail_rate_max": [0.8],
        "hail_rate_p95": [0.7],
    })
    with pytest.raises(ValueError, match="missing annual rate field hail_rate_mean"):
        fragility._add_loss_columns(frame.copy(), "hail", HAZARD_CONFIG["hail"], scope="line")

    frame["hail_rate_mean"] = 0.2
    _, proxy, _, _ = fragility._add_loss_columns(frame, "hail", HAZARD_CONFIG["hail"], scope="line")
    assert frame.loc[0, proxy] == 10.0


def test_entirely_missing_rate_support_is_not_a_zero_proxy() -> None:
    frame = pd.DataFrame({
        "edr_hail": [0.5, 0.0],
        "replacement_cost_usd": [100.0, 100.0],
        "hail_rate": pd.Series([pd.NA, pd.NA], dtype="Float64"),
    })
    _, proxy, _, _ = fragility._add_loss_columns(frame, "hail", HAZARD_CONFIG["hail"])
    assert pd.isna(fragility._sum_metric(frame, proxy))
    assert fragility._metric_coverage(frame, proxy) == (0.0, 2.0)


def test_incomplete_curve_coverage_withholds_cross_hazard_total() -> None:
    eligible = pd.DataFrame(
        {
            "hazard": ["earthquake", "flood"],
            "sub_aal_coverage_fraction": [1.0, 0.9],
            "line_aal_coverage_fraction": [1.0, 0.8],
        }
    )

    assert fragility._incomplete_curve_hazards(eligible) == ["flood"]


def test_invalid_curve_coverage_is_rejected() -> None:
    eligible = pd.DataFrame(
        {
            "hazard": ["flood"],
            "sub_aal_coverage_fraction": [np.nan],
            "line_aal_coverage_fraction": [1.0],
        }
    )

    with pytest.raises(ValueError, match="invalid curve coverage"):
        fragility._incomplete_curve_hazards(eligible)
