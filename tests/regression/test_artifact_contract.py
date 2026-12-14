# Role: enforce the artifact contract across production scripts
# Author: Dennies Bor
# Description: parses producer modules without running them and rejects direct
#              Parquet writes or cache reuse without manifests.

from __future__ import annotations

import ast
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PRODUCER_PATHS = tuple(
    PROJECT_ROOT / "scripts" / name
    for name in (
        "cost_model.py",
        "econ.py",
        "fragility.py",
        "hazard_flood.py",
        "hazard_fzg.py",
        "hazard_geomag.py",
        "hazard_hail.py",
        "hazard_landslide.py",
        "hazard_lightning.py",
        "hazard_seismic.py",
        "hazard_tornado.py",
        "hazard_wildfire.py",
        "hazard_wind.py",
    )
)


def _called_attributes(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }


@pytest.mark.parametrize("producer_path", PRODUCER_PATHS, ids=lambda path: path.stem)
def test_producer_uses_manifest_cache_and_atomic_parquet_writes(
    producer_path: Path,
) -> None:
    attributes = _called_attributes(producer_path)
    source = producer_path.read_text(encoding="utf-8")

    assert "ArtifactSet.for_module" in source
    assert "is_current" in attributes
    assert "write_manifest" in attributes
    assert "to_parquet" not in attributes


def test_lightning_raster_uses_atomic_output_path() -> None:
    source = (PROJECT_ROOT / "scripts" / "hazard_lightning.py").read_text(
        encoding="utf-8"
    )

    assert "with atomic_output_path(RASTER_OUT)" in source
