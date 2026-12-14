# run_pipeline.py
# Role: entry point for the analysis pipeline across hazards
# Author: Dennies Bor
# Description: runs hazard scripts, the cost model, fragility, and economics.
#              Geomagnetic disturbance uses return periods of 100 and 250 years.
#              Pass --force to recompute outputs even when manifests are current.

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict
from dataclasses import dataclass
from datetime import datetime
from datetime import timezone
from pathlib import Path
from time import perf_counter

from configs import HOTSPOTS_DIR
from configs import LOG_DIR
from configs import PROJECT_ROOT
from configs import capture_log_events
from configs import get_logger
import scripts.cost_model as cost_model
import scripts.econ as econ
import scripts.export_validation_contract as export_validation_contract
import scripts.fragility as fragility
import scripts.hazard_flood as hazard_flood
import scripts.hazard_fzg as hazard_fzg
import scripts.hazard_geomag as hazard_geomag
import scripts.hazard_hail as hazard_hail
import scripts.hazard_landslide as hazard_landslide
import scripts.hazard_lightning as hazard_lightning
import scripts.hazard_seismic as hazard_seismic
import scripts.hazard_tornado as hazard_tornado
import scripts.hazard_wildfire as hazard_wildfire
import scripts.hazard_wind as hazard_wind
from utils import atomic_write_json
from utils import risk_contract_manifest
from utils import runtime_versions

log = get_logger("run_pipeline")

PipelineStep = tuple[str, Callable[[], int]]

RUN_REPORT_DIR = LOG_DIR / "pipeline_runs"
ARTIFACT_DIR = HOTSPOTS_DIR


@dataclass(frozen=True)
class StepResult:
    name: str
    status: str
    return_code: int | None
    error: str | None
    started_at: str
    duration_seconds: float

    @property
    def succeeded(self) -> bool:
        return self.status == "succeeded"


def _run_step(name: str, function: Callable[[], int]) -> StepResult:
    log.info("starting pipeline step: %s", name)
    started_at = datetime.now(timezone.utc)
    timer = perf_counter()
    try:
        return_code = function()
    except Exception as error:
        log.error("%s failed: %s", name, error, exc_info=True)
        return StepResult(
            name=name,
            status="failed",
            return_code=None,
            error=f"{type(error).__name__}: {error}",
            started_at=started_at.isoformat(),
            duration_seconds=perf_counter() - timer,
        )

    status = "succeeded" if return_code == 0 else "failed"
    if status == "failed":
        log.error("%s returned nonzero exit code %d", name, return_code)
    return StepResult(
        name=name,
        status=status,
        return_code=return_code,
        error=None,
        started_at=started_at.isoformat(),
        duration_seconds=perf_counter() - timer,
    )


def _run_steps(
    steps: list[PipelineStep],
    *,
    stop_on_failure: bool,
) -> list[StepResult]:
    results = []
    for name, function in steps:
        result = _run_step(name, function)
        results.append(result)
        if not result.succeeded and stop_on_failure:
            break
    return results


def _git_state() -> dict[str, object]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        log.warning("cannot record Git state: %s", error)
        return {"error": str(error)}
    return {"commit": commit, "dirty": bool(status.strip())}


def _artifact_manifests() -> list[dict[str, object]]:
    manifests = []
    for path in sorted(ARTIFACT_DIR.glob("*.manifest.json")):
        relative_path = path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            manifests.append({"path": relative_path, "error": str(error)})
            continue
        manifests.append({"path": relative_path, "manifest": payload})
    return manifests


def _write_run_report(
    *,
    started_at: datetime,
    duration_seconds: float,
    force: bool,
    status: str,
    results: list[StepResult],
    log_events: list[dict[str, str]],
) -> Path:
    completed_at = datetime.now(timezone.utc)
    report_path = RUN_REPORT_DIR / (
        f"pipeline_{completed_at:%Y%m%dT%H%M%S_%fZ}.json"
    )
    failed_steps = [result.name for result in results if not result.succeeded]
    payload: dict[str, object] = {
        "schema_version": 1,
        "started_at": started_at.isoformat(),
        "completed_at": completed_at.isoformat(),
        "duration_seconds": duration_seconds,
        "force": force,
        "status": status,
        "failed_steps": failed_steps,
        "steps": [asdict(result) for result in results],
        "runtime": runtime_versions(),
        "git": _git_state(),
        "artifact_manifests": _artifact_manifests(),
        "log_events": log_events,
        "risk_contract": risk_contract_manifest(),
        "approximations": {
            "status": "declared",
            "annualized_proxy": (
                "reported separately and excluded from probabilistic totals"
            ),
            "scenario_damage": (
                "reported separately and excluded from probabilistic totals"
            ),
            "earthquake_rare_tail": (
                "constant loss to zero annual rate with a truncated-tail "
                "sensitivity bound"
            ),
            "flood_protection": (
                "Aqueduct curve result represents unprotected flood risk"
            ),
            "curve_coverage": (
                "probabilistic total withheld unless earthquake and flood "
                "asset coverage is complete"
            ),
        },
    }
    atomic_write_json(payload, report_path)
    return report_path


def main(*, force: bool = False) -> int:
    hazard_steps = [
        ("seismic",    lambda: hazard_seismic.main(force=force)),
        ("flood",      lambda: hazard_flood.main(force=force)),
        ("landslide",  lambda: hazard_landslide.main(force=force)),
        ("wildfire",   lambda: hazard_wildfire.main(force=force)),
        ("lightning",  lambda: hazard_lightning.main(force=force)),
        ("wind",       lambda: hazard_wind.main(force=force)),
        ("hail",       lambda: hazard_hail.main(force=force)),
        ("tornado",    lambda: hazard_tornado.main(force=force)),
        ("fzg",        lambda: hazard_fzg.main(force=force)),
        ("geomag_100", lambda: hazard_geomag.main(rp=100, force=force)),
        ("geomag_250", lambda: hazard_geomag.main(rp=250, force=force)),
    ]
    derived_steps = [
        ("validation_contract", export_validation_contract.main),
        ("cost_model", lambda: cost_model.main(force=force)),
        ("fragility",  lambda: fragility.main(force=force)),
        ("econ",       lambda: econ.main(force=force)),
    ]

    started_at = datetime.now(timezone.utc)
    timer = perf_counter()
    with capture_log_events() as log_events:
        results = _run_steps(hazard_steps, stop_on_failure=False)
        failed_hazards = [
            result.name for result in results if not result.succeeded
        ]

        if failed_hazards:
            log.error(
                "pipeline stopped before derived stages because hazard steps failed: %s",
                failed_hazards,
            )
            return_code = 1
            status = "failed"
        else:
            derived_results = _run_steps(derived_steps, stop_on_failure=True)
            results.extend(derived_results)
            failed_derived = [
                result.name for result in derived_results if not result.succeeded
            ]
            if failed_derived:
                log.error(
                    "pipeline stopped after derived stage failure: %s",
                    failed_derived[0],
                )
                return_code = 1
                status = "failed"
            else:
                log.info("pipeline complete")
                return_code = 0
                status = "succeeded"

        try:
            report_path = _write_run_report(
                started_at=started_at,
                duration_seconds=perf_counter() - timer,
                force=force,
                status=status,
                results=results,
                log_events=log_events,
            )
        except Exception as error:
            log.error("cannot write pipeline run report: %s", error, exc_info=True)
            return 1

    log.info("wrote pipeline run report: %s", report_path)
    return return_code


def cli() -> None:
    ap = argparse.ArgumentParser(description="Run the full multi-hazard pipeline")
    ap.add_argument("--force", action="store_true", help="recompute all outputs")
    sys.exit(main(force=ap.parse_args().force))


if __name__ == "__main__":
    cli()
