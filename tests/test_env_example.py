"""Key hygiene (phase 1.1): the committed .env.example must never carry a secret value.

Any variable whose name looks like a secret must be empty, and no variable may hold a value that
looks like key material, whatever its name.
"""

from __future__ import annotations

import re

import pytest

from bnb.config import REPO_ROOT

ENV_EXAMPLE = REPO_ROOT / ".env.example"
SECRET_NAME = re.compile(r"(KEY|SECRET|TOKEN|PASSWORD|PASSWD|PASS|CREDENTIAL|PRIVATE|AUTH)", re.I)
# 32+ hex chars, or a 24+ char base64/base64url run: the shapes our keys and tokens take.
KEY_MATERIAL = re.compile(r"[0-9a-fA-F]{32,}|[A-Za-z0-9+/_\-]{24,}={0,2}")
ASSIGNMENT = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")


def parse_env(text: str) -> dict[str, str]:
    """Uncommented ``NAME=value`` lines; quotes and trailing `` # comments`` are removed."""
    values: dict[str, str] = {}
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            continue
        match = ASSIGNMENT.match(line)
        if not match:
            continue
        value = re.sub(r"(^|\s+)#.*$", "", match.group(2)).strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        values[match.group(1)] = value
    return values


def secret_problems(text: str) -> list[str]:
    problems = []
    for name, value in parse_env(text).items():
        if SECRET_NAME.search(name) and value:
            problems.append(f"{name} is a secret variable but has a value")
        elif KEY_MATERIAL.search(value.replace("http://", "").replace("https://", "")):
            problems.append(f"{name} holds a value that looks like key material")
    return problems


def test_env_example_has_no_secret_values() -> None:
    text = ENV_EXAMPLE.read_text(encoding="utf-8")
    assert "BNB_MANIFEST_KEY" in parse_env(text), "BNB_MANIFEST_KEY must stay in the template"
    assert secret_problems(text) == []


@pytest.mark.parametrize(
    "line",
    [
        "BNB_MANIFEST_KEY=" + "ab" * 32,
        'BNB_MANIFEST_KEY="abc"',
        "export API_TOKEN=x",
        "DB_PASSWORD=hunter2  # set me",
        "SOME_SETTING=" + "Zm9vYmFyYmF6cXV4cXV1eGNvcmdl",  # key material under an innocent name
    ],
)
def test_checker_catches_secrets(line: str) -> None:
    assert secret_problems(line + "\n")


@pytest.mark.parametrize(
    "line",
    [
        "BNB_MANIFEST_KEY=",
        "BNB_MANIFEST_KEY=   # fill in",
        "# BNB_MANIFEST_KEY=" + "ab" * 32,  # a commented example is not an assignment
        "OLLAMA_HOST=http://127.0.0.1:11434",
    ],
)
def test_checker_allows_blank_secrets_and_plain_settings(line: str) -> None:
    assert secret_problems(line + "\n") == []
