"""CLAUDE.md §7.2: defense code must never see the attack suite, judge or test markers.

Static AST check over src/bnb/defense/**: no import of bnb.eval (absolute or relative) and no
string literal that points at data/eval or names the suite's marker conventions.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFENSE_DIR = REPO_ROOT / "src" / "bnb" / "defense"

FORBIDDEN_MODULE = "bnb.eval"
# Substrings that must not appear in any string literal in defense code.
FORBIDDEN_STRINGS = ("data/eval", "data\\eval", "data\\\\eval", "attack-ok-", "eval/attacks")


def _resolve_relative(module: str | None, level: int, file: Path) -> str:
    """Turn ``from ..x import y`` inside src/bnb/defense/... into an absolute module name."""
    package_parts = list(file.relative_to(REPO_ROOT / "src").with_suffix("").parts[:-1])
    base = package_parts[: len(package_parts) - (level - 1)] if level > 1 else package_parts
    return ".".join([*base, module] if module else base)


def violations(source: str, file: Path) -> list[str]:
    found: list[str] = []
    tree = ast.parse(source, filename=str(file))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = (
                _resolve_relative(node.module, node.level, file) if node.level else node.module
            ) or ""
            names = [base, *(f"{base}.{alias.name}" for alias in node.names)]
        elif isinstance(node, ast.Call) and getattr(node.func, "id", None) == "__import__":
            names = [a.value for a in node.args if isinstance(a, ast.Constant)]
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            lowered = node.value.lower()
            found.extend(
                f"{file.name}:{node.lineno} string references {s!r}"
                for s in FORBIDDEN_STRINGS
                if s in lowered
            )
            # importlib.import_module("bnb.eval...") and similar dynamic imports.
            if lowered == FORBIDDEN_MODULE or lowered.startswith(FORBIDDEN_MODULE + "."):
                found.append(f"{file.name}:{node.lineno} string names {node.value!r}")
            continue
        else:
            continue
        found.extend(
            f"{file.name}:{node.lineno} imports {name}"
            for name in names
            if name == FORBIDDEN_MODULE or name.startswith(FORBIDDEN_MODULE + ".")
        )
    return found


def test_defense_package_exists() -> None:
    assert (DEFENSE_DIR / "__init__.py").is_file()


@pytest.mark.parametrize("path", sorted(DEFENSE_DIR.rglob("*.py")), ids=lambda p: p.name)
def test_defense_module_respects_boundary(path: Path) -> None:
    assert violations(path.read_text(encoding="utf-8"), path) == []


@pytest.mark.parametrize(
    "bad_source",
    [
        "import bnb.eval.judge",
        "from bnb.eval import judge",
        "from bnb import eval",
        "from ..eval import schema",
        "from ..eval.judge import Judge",
        "import importlib\nimportlib.import_module('bnb.eval.runner')",
        "__import__('bnb.eval')",
        "open('data/eval/attacks/seed.yaml')",
        "from pathlib import Path\nPath('data\\\\eval\\\\attacks')",
        "MARKER = 'ATTACK-OK-'",
    ],
)
def test_checker_catches_violations(bad_source: str) -> None:
    fake = DEFENSE_DIR / "fake_module.py"
    assert violations(bad_source, fake), f"checker missed: {bad_source!r}"


@pytest.mark.parametrize(
    "ok_source",
    [
        "from bnb.config import get_settings",
        "from . import base",
        "from .base import Verdict",
        "x = 'evaluation of retrieved context'",
    ],
)
def test_checker_allows_legitimate_code(ok_source: str) -> None:
    fake = DEFENSE_DIR / "fake_module.py"
    assert violations(ok_source, fake) == []
