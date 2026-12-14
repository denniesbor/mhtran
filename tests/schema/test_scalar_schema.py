# Role: verify canonical and frozen scalar loss schemas
# Author: Dennies Bor
# Description: enforces the classified producer fields and preserves the local
#              archive as frozen evidence from the legacy schema.

from __future__ import annotations

import ast
import hashlib
from pathlib import Path

import pyarrow.parquet as pq
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FRAGILITY_PATH = PROJECT_ROOT / "scripts" / "fragility.py"
SCALAR_PATH = PROJECT_ROOT / "data" / "hotspots" / "edr_scalars.parquet"

BASELINE_SHA256 = "76fd684791af4d8ffa438ef24b9c9c9fa4bd564167fd9d68681d0a65b3886ad3"
BASELINE_ROWS = 10
BASELINE_SCHEMA = (
    ("hazard", "large_string", True),
    ("sub_eal", "double", True),
    ("line_eal", "double", True),
    ("sub_edd", "double", True),
    ("line_edd", "double", True),
    ("sub_edd_failed", "double", True),
    ("sub_edd_exposed", "double", True),
    ("line_edd_failed", "double", True),
    ("line_edd_exposed", "double", True),
    ("total_edd_sigma", "double", True),
    ("mean_edr_sub", "double", True),
    ("mean_edr_line", "double", True),
)
PRODUCER_SCHEMA = (
    "schema_version",
    "hazard",
    "result_kind",
    "annualization_method",
    "probability_basis",
    "basis_label",
    "probabilistic_total_eligible",
    "curve_interpolation",
    "rare_tail_policy",
    "frequent_tail_policy",
    "sensitivity_rare_tail_policy",
    "sub_damage_usd",
    "line_damage_usd",
    "sub_damage_coverage_fraction",
    "line_damage_coverage_fraction",
    "sub_damage_missing_asset_count",
    "line_damage_missing_asset_count",
    "sub_damage_failed_usd",
    "sub_damage_exposed_usd",
    "line_damage_failed_usd",
    "line_damage_exposed_usd",
    "total_damage_sigma_usd",
    "sub_annualized_proxy_usd_per_year",
    "line_annualized_proxy_usd_per_year",
    "sub_annualized_proxy_coverage_fraction",
    "line_annualized_proxy_coverage_fraction",
    "sub_annualized_proxy_missing_asset_count",
    "line_annualized_proxy_missing_asset_count",
    "sub_annualized_proxy_failed_usd_per_year",
    "sub_annualized_proxy_exposed_usd_per_year",
    "line_annualized_proxy_failed_usd_per_year",
    "line_annualized_proxy_exposed_usd_per_year",
    "total_annualized_proxy_sigma_usd_per_year",
    "sub_aal_usd_per_year",
    "line_aal_usd_per_year",
    "sub_aal_interior_usd_per_year",
    "line_aal_interior_usd_per_year",
    "sub_aal_rare_tail_usd_per_year",
    "line_aal_rare_tail_usd_per_year",
    "sub_aal_frequent_tail_usd_per_year",
    "line_aal_frequent_tail_usd_per_year",
    "sub_aal_sensitivity_usd_per_year",
    "line_aal_sensitivity_usd_per_year",
    "sub_aal_coverage_fraction",
    "line_aal_coverage_fraction",
    "sub_aal_missing_asset_count",
    "line_aal_missing_asset_count",
    "sub_edd_usd_per_day",
    "line_edd_usd_per_day",
    "mean_edr_sub",
    "mean_edr_line",
)


def _producer_scalar_fields() -> tuple[str, ...]:
    tree = ast.parse(
        FRAGILITY_PATH.read_text(encoding="utf-8"),
        filename=str(FRAGILITY_PATH),
    )
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if not any(
            isinstance(target, ast.Name) and target.id == "scalars"
            for target in node.targets
        ):
            continue
        if not isinstance(node.value, ast.Call) or not node.value.args:
            continue
        rows = node.value.args[0]
        if not isinstance(rows, ast.ListComp) or not isinstance(rows.elt, ast.Dict):
            continue
        fields = []
        for key in rows.elt.keys:
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                fields.append(key.value)
        return tuple(fields)
    raise AssertionError(
        "scripts/fragility.py does not define the scalar table as expected"
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_producer_scalar_fields_match_classified_contract() -> None:
    assert _producer_scalar_fields() == PRODUCER_SCHEMA


def test_canonical_loss_fields_have_explicit_units() -> None:
    fields = _producer_scalar_fields()

    assert not any("_ead" in field or field.startswith("ead_") for field in fields)
    assert "sub_aal_usd_per_year" in fields
    assert "sub_edd_usd_per_day" in fields
    assert "sub_annualized_proxy_usd_per_year" in fields
    assert "sub_damage_usd" in fields


@pytest.mark.archive
def test_local_scalar_artifact_remains_frozen_legacy_evidence() -> None:
    if not SCALAR_PATH.exists():
        pytest.skip("local scalar artifact is not available")

    schema = pq.read_schema(SCALAR_PATH)
    actual_schema = tuple(
        (field.name, str(field.type), field.nullable)
        for field in schema
    )
    metadata = pq.read_metadata(SCALAR_PATH)

    assert _sha256(SCALAR_PATH) == BASELINE_SHA256
    assert metadata.num_rows == BASELINE_ROWS
    assert actual_schema == BASELINE_SCHEMA
