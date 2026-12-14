# scripts/export_validation_contract.py
# Role: export the MHTran-owned validation exposure interface
# Author: Dennies Bor
# Description: writes the versioned hazard artifact, predictor, unit, and risk
#              metadata consumed by the separate validation repository.

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path

from configs import HOTSPOTS_DIR
from configs import PROJECT_ROOT
from configs import get_logger
from utils.artifacts import atomic_write_json
from utils.risk import validation_contract_manifest

log = get_logger("export_validation_contract")

CONTRACT_OUT = HOTSPOTS_DIR / "validation_contract.json"
SOURCE_SUFFIXES = frozenset({".py", ".toml", ".yaml", ".yml"})


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _producer_state(project_root: Path) -> dict[str, object]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        tracked_diff = subprocess.run(
            ["git", "diff", "--binary", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
        ).stdout
        untracked = subprocess.run(
            ["git", "ls-files", "--others", "--exclude-standard"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError) as error:
        log.warning("cannot record MHTran source state: %s", error)
        return {
            "repository": "MHTran",
            "git_commit": None,
            "git_dirty": None,
            "source_changes_sha256": None,
        }

    source_changes = sha256(tracked_diff)
    for relative_name in sorted(untracked):
        path = project_root / relative_name
        if path.suffix not in SOURCE_SUFFIXES or not path.is_file():
            continue
        source_changes.update(relative_name.encode("utf-8"))
        source_changes.update(b"\0")
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                source_changes.update(block)
        source_changes.update(b"\n")

    return {
        "repository": "MHTran",
        "git_commit": commit,
        "git_dirty": bool(status.strip()),
        "source_changes_sha256": source_changes.hexdigest(),
    }


def _bundle_sha256(payload: Mapping[str, object]) -> str:
    hazards = payload["hazards"]
    artifact_records = {
        validation_id: {
            "substation_artifact": item["substation_artifact"],
            "substation_artifact_sha256": item[
                "substation_artifact_sha256"
            ],
            "substation_artifact_size_bytes": item[
                "substation_artifact_size_bytes"
            ],
        }
        for validation_id, item in hazards.items()
    }
    identity = {
        "schema_version": payload["schema_version"],
        "risk_contract_version": payload["risk_contract_version"],
        "producer_state": payload["producer_state"],
        "artifacts": artifact_records,
    }
    encoded = json.dumps(
        identity,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def build_validation_contract(
    *,
    model_dir: Path,
    producer_state: Mapping[str, object],
) -> dict[str, object]:
    payload = validation_contract_manifest()
    payload["producer_state"] = dict(producer_state)
    for validation_id, item in payload["hazards"].items():
        artifact_path = model_dir / item["substation_artifact"]
        if not artifact_path.is_file():
            raise FileNotFoundError(
                f"{validation_id} validation artifact missing: {artifact_path}"
            )
        item["substation_artifact_sha256"] = _sha256_file(artifact_path)
        item["substation_artifact_size_bytes"] = artifact_path.stat().st_size
    payload["model_output_bundle_sha256"] = _bundle_sha256(payload)
    return payload


def main(
    *,
    output_path: Path = CONTRACT_OUT,
    model_dir: Path | None = None,
    producer_state: Mapping[str, object] | None = None,
) -> int:
    effective_model_dir = output_path.parent if model_dir is None else model_dir
    effective_state = (
        _producer_state(PROJECT_ROOT)
        if producer_state is None
        else producer_state
    )
    payload = build_validation_contract(
        model_dir=effective_model_dir,
        producer_state=effective_state,
    )
    atomic_write_json(payload, output_path)
    log.info(
        "wrote %s with %d checksummed validation exposure predictors",
        output_path,
        len(payload["hazards"]),
    )
    return 0


def cli() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=CONTRACT_OUT,
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
    )
    arguments = parser.parse_args()
    sys.exit(
        main(
            output_path=arguments.output,
            model_dir=arguments.model_dir,
        )
    )


if __name__ == "__main__":
    cli()
