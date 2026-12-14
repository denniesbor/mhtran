# Role: verify the MHTran-to-validation exposure interface
# Author: Dennies Bor
# Description: tests exact artifact and unit mappings, risk classification
#              linkage, registry validation, and deterministic JSON export.

from __future__ import annotations

import json
from dataclasses import replace
from hashlib import sha256

import pytest

from scripts import export_validation_contract
from utils.risk import HAZARD_REGISTRY
from utils.risk import RISK_CONTRACT_VERSION
from utils.risk import VALIDATION_CONTRACT_VERSION
from utils.risk import VALIDATION_EXPOSURE_REGISTRY
from utils.risk import validation_contract_manifest
from utils.risk import validate_validation_exposure_registry


EXPECTED_PREDICTORS = {
    "flood": ("subs_flood.parquet", "flood_depth_m", "m"),
    "fzg": ("subs_fzg.parquet", "R_50RP", "cm"),
    "hail": ("subs_hail.parquet", "hail_rate", "events_per_year"),
    "landslide": (
        "subs_landslide.parquet",
        "ls_susc",
        "susceptible_10m_cells_per_90m_cell",
    ),
    "lightning": (
        "subs_lightning.parquet",
        "ltng_rate",
        "flashes_per_km2_per_year",
    ),
    "seismic": ("subs_seismic.parquet", "pga_475", "g"),
    "tornado": (
        "subs_tornado.parquet",
        "annual_hit_rate",
        "hits_per_year",
    ),
    "wildfire": (
        "subs_wildfire.parquet",
        "whp_cnt",
        "continuous_integer_index",
    ),
    "wind": ("subs_wind.parquet", "pe_5pct_maxwind", "knots"),
}
PRODUCER_STATE = {
    "repository": "MHTran",
    "git_commit": "1" * 40,
    "git_dirty": False,
    "source_changes_sha256": sha256(b"").hexdigest(),
}


def _write_validation_artifacts(tmp_path, *, exclude: str | None = None) -> None:
    for validation_id, contract in VALIDATION_EXPOSURE_REGISTRY.items():
        if validation_id == exclude:
            continue
        (tmp_path / contract.substation_artifact).write_bytes(
            f"{validation_id}\n".encode("utf-8")
        )


def test_validation_predictor_mapping_is_exact() -> None:
    observed = {
        validation_id: (
            contract.substation_artifact,
            contract.predictor_field,
            contract.predictor_unit,
        )
        for validation_id, contract in VALIDATION_EXPOSURE_REGISTRY.items()
    }

    assert observed == EXPECTED_PREDICTORS
    assert VALIDATION_EXPOSURE_REGISTRY["seismic"].risk_hazard_id == "earthquake"


def test_validation_manifest_links_exposure_to_risk_classification() -> None:
    manifest = validation_contract_manifest()

    assert manifest["schema_version"] == VALIDATION_CONTRACT_VERSION
    assert manifest["risk_contract_version"] == RISK_CONTRACT_VERSION
    assert manifest["required_substation_fields"] == ["lon", "lat"]
    assert manifest["consumer_rules"] == {
        "missing_predictor": "exclude_not_zero",
        "cross_hazard_combination": (
            "rank_within_hazard_before_composition"
        ),
        "loss_interpretation": "predictors_are_not_annualized_loss",
    }
    for validation_id, item in manifest["hazards"].items():
        risk = HAZARD_REGISTRY[item["risk_hazard_id"]]
        assert item["validation_hazard_id"] == validation_id
        assert item["predictor_role"] == "validation_exposure_not_loss"
        assert item["risk_probability_basis"] == risk.probability_basis.value
        assert item["risk_annualization_method"] == risk.annualization_method.value
        assert item["risk_result_kind"] == risk.result_kind.value
        assert (
            item["risk_probabilistic_total_eligible"]
            is risk.probabilistic_total_eligible
        )


def test_validation_manifest_is_json_serializable() -> None:
    encoded = json.dumps(validation_contract_manifest())

    assert '"contract_kind": "mhtran_validation_exposure"' in encoded


def test_wind_description_records_supplied_definition_and_open_source_questions() -> None:
    wind = validation_contract_manifest()["hazards"]["wind"]

    assert wind["predictor_field"] == "pe_5pct_maxwind"
    assert wind["predictor_unit"] == "knots"
    assert "Bloemendaal" in wind["predictor_description"]
    assert "1 minute sustained" in wind["predictor_description"]
    assert "annual basis" in wind["predictor_description"]
    assert "NA meaning" in wind["predictor_description"]
    assert "unconfirmed" in wind["predictor_description"]
    assert "NOAA" not in wind["predictor_description"]
    assert wind["risk_probabilistic_total_eligible"] is False


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("risk_hazard_id", "missing", "unknown risk hazard"),
        ("substation_artifact", "../subs.parquet", "parquet filename"),
        ("predictor_unit", "", "predictor unit"),
    ),
)
def test_validation_registry_rejects_invalid_contracts(
    field,
    value,
    message,
) -> None:
    flood = VALIDATION_EXPOSURE_REGISTRY["flood"]
    invalid = {"flood": replace(flood, **{field: value})}

    with pytest.raises(ValueError, match=message):
        validate_validation_exposure_registry(invalid, HAZARD_REGISTRY)


def test_validation_contract_export_is_deterministic(tmp_path) -> None:
    output_path = tmp_path / "validation_contract.json"
    _write_validation_artifacts(tmp_path)

    assert export_validation_contract.main(
        output_path=output_path,
        producer_state=PRODUCER_STATE,
    ) == 0
    first_export = output_path.read_bytes()
    assert export_validation_contract.main(
        output_path=output_path,
        producer_state=PRODUCER_STATE,
    ) == 0

    assert output_path.read_bytes() == first_export
    exported = json.loads(first_export)
    assert exported["producer_state"] == PRODUCER_STATE
    assert len(exported["model_output_bundle_sha256"]) == 64
    assert exported["hazards"]["flood"]["substation_artifact_sha256"] == (
        sha256(b"flood\n").hexdigest()
    )
    assert exported["hazards"]["flood"][
        "substation_artifact_size_bytes"
    ] == len(b"flood\n")


def test_validation_contract_export_requires_every_artifact(tmp_path) -> None:
    _write_validation_artifacts(tmp_path, exclude="wind")

    with pytest.raises(FileNotFoundError, match="wind validation artifact"):
        export_validation_contract.build_validation_contract(
            model_dir=tmp_path,
            producer_state=PRODUCER_STATE,
        )
