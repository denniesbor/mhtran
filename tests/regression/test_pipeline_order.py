# Role: verify dependency order in the main pipeline
# Author: Dennies Bor
# Description: reads the pipeline syntax without importing data modules and
#              checks dependencies that must precede fragility and economics.

from __future__ import annotations

import ast
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PIPELINE_PATH = PROJECT_ROOT / "run_pipeline.py"


def _pipeline_tree() -> ast.Module:
    return ast.parse(PIPELINE_PATH.read_text(encoding="utf-8"), filename=str(PIPELINE_PATH))


def _pipeline_step_names(variable_name: str) -> list[str]:
    for node in ast.walk(_pipeline_tree()):
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(target, ast.Name) and target.id == variable_name for target in node.targets):
            continue
        if not isinstance(node.value, ast.List):
            continue
        names = []
        for element in node.value.elts:
            if (
                isinstance(element, ast.Tuple)
                and element.elts
                and isinstance(element.elts[0], ast.Constant)
                and isinstance(element.elts[0].value, str)
            ):
                names.append(element.elts[0].value)
        return names
    raise AssertionError(f"run_pipeline.py does not define {variable_name}")


def _pipeline_import_aliases() -> set[str]:
    aliases = set()
    for node in _pipeline_tree().body:
        if not isinstance(node, ast.Import):
            continue
        for name in node.names:
            aliases.add(name.asname or name.name)
    return aliases


def test_cost_model_precedes_fragility() -> None:
    names = _pipeline_step_names("derived_steps")

    assert "cost_model" in names
    assert names.index("cost_model") < names.index("fragility")


def test_validation_contract_precedes_damage_stages() -> None:
    names = _pipeline_step_names("derived_steps")

    assert names.index("validation_contract") < names.index("cost_model")


def test_fragility_precedes_economics() -> None:
    names = _pipeline_step_names("derived_steps")

    assert names.index("fragility") < names.index("econ")


def test_cost_model_step_has_an_import() -> None:
    assert "cost_model" in _pipeline_import_aliases()


def test_pipeline_step_names_are_unique() -> None:
    names = [
        *_pipeline_step_names("hazard_steps"),
        *_pipeline_step_names("derived_steps"),
    ]

    assert len(names) == len(set(names))
