# Role: verify artifact manifests and atomic file promotion
# Author: Dennies Bor
# Description: uses temporary files to test checksums, invalidation, optional
#              dependencies, and recovery from interrupted writes.

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from utils.artifacts import ArtifactSet
from utils.artifacts import atomic_output_path
from utils.artifacts import atomic_write_parquet


def _artifact_set(
    root: Path,
    *,
    parameters: dict[str, str | int] | None = None,
    optional_dependencies: tuple[Path, ...] = (),
) -> ArtifactSet:
    parameter_values = {} if parameters is None else parameters
    return ArtifactSet(
        producer="test_producer",
        outputs=(root / "output.parquet",),
        dependencies=(root / "input.txt",),
        parameters=parameter_values,
        optional_dependencies=optional_dependencies,
        root=root,
    )


def test_manifest_marks_unchanged_dependencies_and_outputs_current(
    tmp_path: Path,
) -> None:
    (tmp_path / "input.txt").write_text("input", encoding="utf-8")
    pd.DataFrame({"value": [1]}).to_parquet(tmp_path / "output.parquet")
    artifacts = _artifact_set(tmp_path)

    assert artifacts.is_current() is False

    artifacts.write_manifest()

    assert artifacts.is_current() is True


def test_changed_dependency_invalidates_manifest(tmp_path: Path) -> None:
    input_path = tmp_path / "input.txt"
    input_path.write_text("first", encoding="utf-8")
    pd.DataFrame({"value": [1]}).to_parquet(tmp_path / "output.parquet")
    artifacts = _artifact_set(tmp_path)
    artifacts.write_manifest()

    input_path.write_text("second", encoding="utf-8")

    assert artifacts.is_current() is False


def test_changed_file_in_dependency_directory_invalidates_manifest(
    tmp_path: Path,
) -> None:
    input_dir = tmp_path / "inputs"
    input_dir.mkdir()
    nested_input = input_dir / "nested.txt"
    nested_input.write_text("first", encoding="utf-8")
    pd.DataFrame({"value": [1]}).to_parquet(tmp_path / "output.parquet")
    artifacts = ArtifactSet(
        producer="test_producer",
        outputs=(tmp_path / "output.parquet",),
        dependencies=(input_dir,),
        root=tmp_path,
    )
    artifacts.write_manifest()

    nested_input.write_text("second", encoding="utf-8")

    assert artifacts.is_current() is False


def test_changed_output_invalidates_manifest(tmp_path: Path) -> None:
    (tmp_path / "input.txt").write_text("input", encoding="utf-8")
    output_path = tmp_path / "output.parquet"
    pd.DataFrame({"value": [1]}).to_parquet(output_path)
    artifacts = _artifact_set(tmp_path)
    artifacts.write_manifest()

    pd.DataFrame({"value": [2]}).to_parquet(output_path)

    assert artifacts.is_current() is False


def test_changed_parameters_invalidate_manifest(tmp_path: Path) -> None:
    (tmp_path / "input.txt").write_text("input", encoding="utf-8")
    pd.DataFrame({"value": [1]}).to_parquet(tmp_path / "output.parquet")
    _artifact_set(tmp_path, parameters={"return_period": 100}).write_manifest()

    changed = _artifact_set(tmp_path, parameters={"return_period": 250})

    assert changed.is_current() is False


def test_appearing_optional_dependency_invalidates_manifest(tmp_path: Path) -> None:
    (tmp_path / "input.txt").write_text("input", encoding="utf-8")
    pd.DataFrame({"value": [1]}).to_parquet(tmp_path / "output.parquet")
    optional_path = tmp_path / "optional.txt"
    artifacts = _artifact_set(
        tmp_path,
        optional_dependencies=(optional_path,),
    )
    artifacts.write_manifest()

    assert artifacts.is_current() is True

    optional_path.write_text("available", encoding="utf-8")

    assert artifacts.is_current() is False


def test_missing_required_dependency_is_rejected(tmp_path: Path) -> None:
    pd.DataFrame({"value": [1]}).to_parquet(tmp_path / "output.parquet")
    artifacts = _artifact_set(tmp_path)

    with pytest.raises(FileNotFoundError, match="declared artifact dependency missing"):
        artifacts.write_manifest()


def test_atomic_parquet_write_replaces_complete_file(tmp_path: Path) -> None:
    output_path = tmp_path / "output.parquet"
    pd.DataFrame({"value": [1]}).to_parquet(output_path)

    atomic_write_parquet(pd.DataFrame({"value": [2, 3]}), output_path)

    result = pd.read_parquet(output_path)
    assert result["value"].tolist() == [2, 3]
    assert not list(tmp_path.glob(".output.parquet.*.tmp"))


def test_interrupted_atomic_write_preserves_previous_file(tmp_path: Path) -> None:
    output_path = tmp_path / "output.txt"
    output_path.write_text("complete", encoding="utf-8")

    with pytest.raises(RuntimeError, match="interrupted"):
        with atomic_output_path(output_path) as temporary_path:
            temporary_path.write_text("partial", encoding="utf-8")
            raise RuntimeError("interrupted")

    assert output_path.read_text(encoding="utf-8") == "complete"
    assert not list(tmp_path.glob(".output.txt.*.tmp"))


def test_module_variants_use_distinct_manifest_paths(tmp_path: Path) -> None:
    module_path = tmp_path / "producer.py"
    module_path.write_text("value = 1\n", encoding="utf-8")
    first = ArtifactSet.for_module(
        module_path,
        outputs=(tmp_path / "first.parquet",),
        dependencies=(),
        variant="100yr",
        root=tmp_path,
    )
    second = ArtifactSet.for_module(
        module_path,
        outputs=(tmp_path / "second.parquet",),
        dependencies=(),
        variant="250yr",
        root=tmp_path,
    )

    assert first.manifest_path.name == "producer_100yr.manifest.json"
    assert second.manifest_path.name == "producer_250yr.manifest.json"
    assert first.manifest_path != second.manifest_path
