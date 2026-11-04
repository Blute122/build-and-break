"""docs/DEFENSE_RULES.md must match the code (it is the reviewed rule set)."""

from __future__ import annotations

import importlib.util

from bnb.config import REPO_ROOT


def test_defense_rules_doc_is_up_to_date() -> None:
    path = REPO_ROOT / "scripts" / "export_defense_rules.py"
    spec = importlib.util.spec_from_file_location("export_defense_rules", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    current = (REPO_ROOT / "docs" / "DEFENSE_RULES.md").read_text(encoding="utf-8")
    assert current == module.render(), "run scripts/export_defense_rules.py"
