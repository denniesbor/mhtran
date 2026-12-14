# Role: manage reproducible artifact caches and atomic file promotion
# Author: Dennies Bor
# Description: fingerprints declared dependencies and outputs with SHA-256,
#              writes completion manifests, and promotes files atomically.

from __future__ import annotations

import json
import os
import platform
import tempfile
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from dataclasses import field
from datetime import datetime
from datetime import timezone
from hashlib import sha256
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version
from pathlib import Path
from typing import Protocol

from configs import PROJECT_ROOT
from configs import get_logger

log = get_logger(__name__)

MANIFEST_SCHEMA_VERSION = 1
RUNTIME_PACKAGES = (
    "geopandas",
    "numpy",
    "pandas",
    "pyarrow",
    "rasterio",
    "scipy",
    "xarray",
)

ParameterValue = str | int | float | bool | None


class _ParquetWritable(Protocol):
    def to_parquet(self, path: Path) -> object:
        ...


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _relative_path(path: Path, root: Path) -> str:
    resolved_path = path.resolve()
    resolved_root = root.resolve()
    try:
        return resolved_path.relative_to(resolved_root).as_posix()
    except ValueError as error:
        raise ValueError(
            f"artifact path {resolved_path} is outside manifest root {resolved_root}"
        ) from error


def _path_record(
    path: Path,
    *,
    root: Path,
    optional: bool,
) -> dict[str, str | int]:
    relative_path = _relative_path(path, root)
    if not path.exists():
        if optional:
            return {"path": relative_path, "kind": "missing"}
        raise FileNotFoundError(f"declared artifact dependency missing: {path}")

    if path.is_file():
        return {
            "path": relative_path,
            "kind": "file",
            "sha256": _sha256_file(path),
            "size_bytes": path.stat().st_size,
        }

    if not path.is_dir():
        raise ValueError(f"declared artifact dependency is not a file or directory: {path}")

    digest = sha256()
    size_bytes = 0
    file_count = 0
    files = sorted(
        (candidate for candidate in path.rglob("*") if candidate.is_file()),
        key=lambda candidate: candidate.relative_to(path).as_posix(),
    )
    for candidate in files:
        file_path = candidate.relative_to(path).as_posix()
        file_size = candidate.stat().st_size
        file_hash = _sha256_file(candidate)
        digest.update(file_path.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(file_size).encode("ascii"))
        digest.update(b"\0")
        digest.update(file_hash.encode("ascii"))
        digest.update(b"\n")
        size_bytes += file_size
        file_count += 1

    return {
        "path": relative_path,
        "kind": "directory",
        "sha256": digest.hexdigest(),
        "size_bytes": size_bytes,
        "file_count": file_count,
    }


def _path_records(
    paths: Sequence[Path],
    *,
    root: Path,
    optional_paths: Sequence[Path] = (),
) -> list[dict[str, str | int]]:
    required = {path.resolve(): path for path in paths}
    optional = {
        path.resolve(): path
        for path in optional_paths
        if path.resolve() not in required
    }
    records = [
        _path_record(path, root=root, optional=False)
        for _, path in sorted(required.items(), key=lambda item: str(item[0]))
    ]
    records.extend(
        _path_record(path, root=root, optional=True)
        for _, path in sorted(optional.items(), key=lambda item: str(item[0]))
    )
    return sorted(records, key=lambda record: str(record["path"]))


def runtime_versions() -> dict[str, str]:
    versions = {
        "platform": platform.platform(),
        "python": platform.python_version(),
    }
    for package in RUNTIME_PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue
    return versions


def source_dependencies(module_file: str | Path) -> list[Path]:
    module_path = Path(module_file).resolve()
    utility_paths = sorted(Path(__file__).resolve().parent.glob("*.py"))
    config_paths = sorted((PROJECT_ROOT / "configs").glob("*.py"))
    return [module_path, *utility_paths, *config_paths]


@contextmanager
def atomic_output_path(path: Path) -> Iterator[Path]:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    temporary_path.unlink()

    try:
        yield temporary_path
        if not temporary_path.is_file():
            raise FileNotFoundError(
                f"atomic writer did not create expected temporary file: {temporary_path}"
            )
        os.replace(temporary_path, path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def atomic_write_json(payload: Mapping[str, object], path: Path) -> None:
    with atomic_output_path(path) as temporary_path:
        with temporary_path.open("w", encoding="utf-8") as destination:
            json.dump(payload, destination, indent=2, sort_keys=True)
            destination.write("\n")
            destination.flush()
            os.fsync(destination.fileno())


def atomic_write_parquet(frame: _ParquetWritable, path: Path) -> None:
    with atomic_output_path(path) as temporary_path:
        frame.to_parquet(temporary_path)


@dataclass(frozen=True)
class ArtifactSet:
    producer: str
    outputs: tuple[Path, ...]
    dependencies: tuple[Path, ...]
    parameters: Mapping[str, ParameterValue] = field(default_factory=dict)
    optional_dependencies: tuple[Path, ...] = ()
    root: Path = PROJECT_ROOT

    def __post_init__(self) -> None:
        if not self.producer:
            raise ValueError("artifact producer must not be empty")
        if not self.outputs:
            raise ValueError(f"artifact producer {self.producer} has no outputs")
        if len(set(self.outputs)) != len(self.outputs):
            raise ValueError(f"artifact producer {self.producer} has duplicate outputs")
        json.dumps(dict(self.parameters), sort_keys=True)

    @classmethod
    def for_module(
        cls,
        module_file: str | Path,
        *,
        outputs: Sequence[Path],
        dependencies: Sequence[Path],
        parameters: Mapping[str, ParameterValue] | None = None,
        optional_dependencies: Sequence[Path] = (),
        variant: str | None = None,
        root: Path = PROJECT_ROOT,
    ) -> ArtifactSet:
        parameter_values = {} if parameters is None else dict(parameters)
        module_name = Path(module_file).stem
        producer = module_name if variant is None else f"{module_name}_{variant}"
        return cls(
            producer=producer,
            outputs=tuple(outputs),
            dependencies=(
                *tuple(dependencies),
                *tuple(source_dependencies(module_file)),
            ),
            parameters=parameter_values,
            optional_dependencies=tuple(optional_dependencies),
            root=root,
        )

    @property
    def manifest_path(self) -> Path:
        return self.outputs[0].parent / f"{self.producer}.manifest.json"

    def is_current(self) -> bool:
        if not self.manifest_path.is_file():
            return False
        if any(not output.is_file() for output in self.outputs):
            return False

        try:
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            log.warning("cannot read artifact manifest %s: %s", self.manifest_path, error)
            return False

        required_fields = {
            "schema_version",
            "producer",
            "parameters",
            "runtime",
            "dependencies",
            "outputs",
        }
        missing_fields = sorted(required_fields - set(manifest))
        if missing_fields:
            log.warning(
                "artifact manifest %s missing fields: %s",
                self.manifest_path,
                missing_fields,
            )
            return False

        expected = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "producer": self.producer,
            "parameters": dict(self.parameters),
            "runtime": runtime_versions(),
            "dependencies": _path_records(
                self.dependencies,
                root=self.root,
                optional_paths=self.optional_dependencies,
            ),
            "outputs": _path_records(self.outputs, root=self.root),
        }
        return all(manifest[field_name] == value for field_name, value in expected.items())

    def write_manifest(self) -> None:
        payload: dict[str, object] = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "producer": self.producer,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "parameters": dict(self.parameters),
            "runtime": runtime_versions(),
            "dependencies": _path_records(
                self.dependencies,
                root=self.root,
                optional_paths=self.optional_dependencies,
            ),
            "outputs": _path_records(self.outputs, root=self.root),
        }
        atomic_write_json(payload, self.manifest_path)
