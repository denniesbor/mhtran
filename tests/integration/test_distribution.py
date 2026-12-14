# Role: verify the standalone distribution contains its runtime modules
# Author: Dennies Bor
# Description: builds a wheel in temporary storage and checks installed imports
#              without relying on the source tree or running scientific producers.

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from zipfile import ZipFile

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_PACKAGES = ("configs", "scripts", "utils", "preprocess", "viz")


@pytest.fixture(scope="module")
def distribution(tmp_path_factory):
    directory = tmp_path_factory.mktemp("distribution")
    source = directory / "source"
    source.mkdir()
    for name in ("pyproject.toml", "run_pipeline.py", "run_viz.py"):
        shutil.copy2(PROJECT_ROOT / name, source / name)
    for name in RUNTIME_PACKAGES:
        shutil.copytree(
            PROJECT_ROOT / name,
            source / name,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    result = subprocess.run(
        [sys.executable, "-c", "from setuptools.build_meta import build_wheel; build_wheel('wheelhouse')"],
        cwd=source,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    wheels = list((source / "wheelhouse").glob("*.whl"))
    assert len(wheels) == 1
    installed = directory / "installed"
    with ZipFile(wheels[0]) as wheel:
        members = set(wheel.namelist())
        wheel.extractall(installed)
    metadata = tomllib.loads((source / "pyproject.toml").read_text())
    return directory, installed, members, metadata["project"]["scripts"]


def test_wheel_contains_declared_commands_and_population_allocator(distribution):
    _, _, members, entry_points = distribution
    modules = {target.partition(":")[0] for target in entry_points.values()}
    modules.update({"preprocess.allocate_population", "viz.ead_hazard"})
    required = {name.replace(".", "/") + ".py" for name in modules}
    assert required <= members, sorted(required - members)


def test_wheel_command_imports_resolve_to_the_installed_copy(distribution):
    directory, installed, _, entry_points = distribution
    script = """
import importlib
from importlib.machinery import PathFinder
import json
from pathlib import Path
import sys

installed = Path(sys.argv[1]).resolve()
entry_points = json.loads(sys.argv[2])
packages = json.loads(sys.argv[3])
for name in packages:
    assert PathFinder.find_spec(name, [str(installed)]) is not None, name
sys.path.insert(0, str(installed))
for name, target in entry_points.items():
    module_name, _, attribute = target.partition(":")
    module = importlib.import_module(module_name)
    assert Path(module.__file__).resolve().is_relative_to(installed), module.__file__
    assert callable(getattr(module, attribute)), name
module = importlib.import_module("preprocess.allocate_population")
assert Path(module.__file__).resolve().is_relative_to(installed), module.__file__
for name, module in tuple(sys.modules.items()):
    if name.partition(".")[0] in packages and getattr(module, "__file__", None):
        assert Path(module.__file__).resolve().is_relative_to(installed), (name, module.__file__)
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script, str(installed), json.dumps(entry_points), json.dumps(RUNTIME_PACKAGES)],
        cwd=directory,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_population_command_help_runs_without_the_source_tree(distribution):
    directory, installed, _, _ = distribution
    script = """
from importlib.machinery import PathFinder
from pathlib import Path
import runpy
import sys

installed = Path(sys.argv.pop(1)).resolve()
assert PathFinder.find_spec("preprocess", [str(installed)]) is not None
sys.path.insert(0, str(installed))
runpy.run_module("preprocess.allocate_population", run_name="__main__")
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script, str(installed), "--help"],
        cwd=directory,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "--coincident-policy" in result.stdout
    assert "--outside-source-policy" in result.stdout
