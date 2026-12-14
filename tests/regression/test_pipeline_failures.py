# Role: verify failure handling in the main pipeline
# Author: Dennies Bor
# Description: replaces pipeline steps with recorders and checks phase behavior,
#              failure handling, and argument forwarding.

from __future__ import annotations

import json
from pathlib import Path
from types import ModuleType

import pytest

import run_pipeline


HAZARD_NAMES = (
    "seismic",
    "flood",
    "landslide",
    "wildfire",
    "lightning",
    "wind",
    "hail",
    "tornado",
    "fzg",
    "geomag_100",
    "geomag_250",
)
DERIVED_NAMES = ("cost_model", "fragility", "econ")
SIMPLE_MODULES: tuple[tuple[str, ModuleType], ...] = (
    ("seismic", run_pipeline.hazard_seismic),
    ("flood", run_pipeline.hazard_flood),
    ("landslide", run_pipeline.hazard_landslide),
    ("wildfire", run_pipeline.hazard_wildfire),
    ("lightning", run_pipeline.hazard_lightning),
    ("wind", run_pipeline.hazard_wind),
    ("hail", run_pipeline.hazard_hail),
    ("tornado", run_pipeline.hazard_tornado),
    ("fzg", run_pipeline.hazard_fzg),
    ("cost_model", run_pipeline.cost_model),
    ("fragility", run_pipeline.fragility),
    ("econ", run_pipeline.econ),
)


@pytest.fixture(autouse=True)
def _isolate_pipeline_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    monkeypatch.setattr(run_pipeline, "ARTIFACT_DIR", artifact_dir)
    monkeypatch.setattr(run_pipeline, "RUN_REPORT_DIR", tmp_path / "reports")
    monkeypatch.setattr(run_pipeline, "PROJECT_ROOT", tmp_path)


def _install_recorders(
    monkeypatch: pytest.MonkeyPatch,
    outcomes: dict[str, int | Exception] | None = None,
) -> list[tuple[str, bool]]:
    calls: list[tuple[str, bool]] = []
    configured_outcomes = outcomes or {}

    def record(name: str, force: bool) -> int:
        calls.append((name, force))
        outcome = configured_outcomes[name] if name in configured_outcomes else 0
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    for name, module in SIMPLE_MODULES:
        def step_main(*, force: bool, step_name: str = name) -> int:
            return record(step_name, force)

        monkeypatch.setattr(module, "main", step_main)

    def geomag_main(*, rp: int, force: bool) -> int:
        return record(f"geomag_{rp}", force)

    monkeypatch.setattr(run_pipeline.hazard_geomag, "main", geomag_main)
    monkeypatch.setattr(
        run_pipeline.export_validation_contract,
        "main",
        lambda: 0,
    )
    return calls


def test_success_runs_hazards_then_derived_steps_and_forwards_force(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _install_recorders(monkeypatch)

    assert run_pipeline.main(force=True) == 0
    assert [name for name, _ in calls] == [*HAZARD_NAMES, *DERIVED_NAMES]
    assert all(force for _, force in calls)


def test_nonzero_hazard_runs_remaining_hazards_and_blocks_derived_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _install_recorders(monkeypatch, {"flood": 7})

    assert run_pipeline.main() == 1
    assert [name for name, _ in calls] == list(HAZARD_NAMES)


def test_hazard_exception_runs_remaining_hazards_and_blocks_derived_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _install_recorders(monkeypatch, {"wind": RuntimeError("wind failed")})

    assert run_pipeline.main() == 1
    assert [name for name, _ in calls] == list(HAZARD_NAMES)


def test_cost_failure_blocks_fragility_and_economics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _install_recorders(monkeypatch, {"cost_model": 3})

    assert run_pipeline.main() == 1
    assert [name for name, _ in calls] == [*HAZARD_NAMES, "cost_model"]


def test_validation_contract_failure_blocks_damage_stages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _install_recorders(monkeypatch)
    monkeypatch.setattr(
        run_pipeline.export_validation_contract,
        "main",
        lambda: 3,
    )

    assert run_pipeline.main() == 1
    assert [name for name, _ in calls] == list(HAZARD_NAMES)


def test_fragility_exception_blocks_economics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _install_recorders(
        monkeypatch,
        {"fragility": RuntimeError("fragility failed")},
    )

    assert run_pipeline.main() == 1
    assert [name for name, _ in calls] == [
        *HAZARD_NAMES,
        "cost_model",
        "fragility",
    ]


def test_failed_run_report_records_failure_and_step_results(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install_recorders(monkeypatch, {"flood": 7})

    assert run_pipeline.main() == 1

    reports = list((tmp_path / "reports").glob("pipeline_*.json"))
    assert len(reports) == 1
    report = json.loads(reports[0].read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert report["failed_steps"] == ["flood"]
    assert [step["name"] for step in report["steps"]] == list(HAZARD_NAMES)
    assert any(
        event["level"] == "ERROR" and "flood" in event["message"]
        for event in report["log_events"]
    )
    assert report["approximations"]["status"] == "declared"
    assert "earthquake_rare_tail" in report["approximations"]
    assert report["approximations"]["flood_protection"] == (
        "Aqueduct curve result represents unprotected flood risk"
    )
    assert "curve_coverage" in report["approximations"]
    assert report["risk_contract"]["days_per_year"] == 365.2425
    assert "scientific_contract_status" not in report
