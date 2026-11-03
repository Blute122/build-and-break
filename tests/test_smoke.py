"""Smoke test: the package imports, config loads, and no code binds to all interfaces."""

from __future__ import annotations

import importlib
import pkgutil
import re
from pathlib import Path

import bnb
from bnb.config import get_settings

REPO_ROOT = Path(__file__).resolve().parents[1]
ALL_INTERFACES = re.compile(r"0\.0\.0\.0|::/0|\[::\]")


def test_every_module_imports() -> None:
    for module in pkgutil.walk_packages(bnb.__path__, prefix="bnb."):
        importlib.import_module(module.name)


def test_settings_load() -> None:
    assert get_settings().api.host == "127.0.0.1"


def test_no_all_interface_bindings_in_source_or_config() -> None:
    files = [*(REPO_ROOT / "src").rglob("*.py"), *(REPO_ROOT / "config").glob("*.yaml")]
    offenders = [str(f) for f in files if ALL_INTERFACES.search(f.read_text(encoding="utf-8"))]
    assert offenders == []
