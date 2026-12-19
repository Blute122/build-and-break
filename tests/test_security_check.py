"""Phase 10: the AST scan behind scripts/security_check.py finds banned calls and imports."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from security_check import dangerous_calls


@pytest.mark.parametrize(
    ("source", "what"),
    [
        ("eval('1')", "eval()"),
        ("exec(code)", "exec()"),
        ("import pickle", "import pickle"),
        ("from marshal import loads", "import marshal"),
        ("import subprocess", "import subprocess"),
        ("import torch\ntorch.load(p)", "torch.load()"),
        ("import os\nos.system(c)", "os.system()"),
        ("import yaml\nyaml.load(t)", "yaml.load() without SafeLoader"),
    ],
)
def test_banned_calls_are_found(source: str, what: str) -> None:
    assert what in [w for _, w in dangerous_calls(source)]


@pytest.mark.parametrize(
    "source",
    [
        "import yaml\nyaml.safe_load(t)",
        "import yaml\nyaml.load(t, Loader=yaml.SafeLoader)",
        "import json\njson.loads(s)",
        "def evaluate(x):\n    return x",
        "from safetensors.torch import load_file\nload_file(p)",
    ],
)
def test_safe_code_passes(source: str) -> None:
    assert dangerous_calls(source) == []
