from __future__ import annotations

import pytest

from bnb.ingest.ids import CanonicalIdError, find_ids, validate


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("What is CVE-2014-7169?", ["CVE-2014-7169"]),
        ("explain cve-2021-44228", ["CVE-2021-44228"]),
        ("Is CWE-079 the same as CWE 89?", ["CWE-79", "CWE-89"]),
        ("ATT&CK T1053.005 vs T1053", ["T1053.005", "T1053"]),
        ("OWASP LLM01 and LLM08:2025", ["LLM01:2025", "LLM08:2025"]),
        ("LLM1 risk", ["LLM01:2025"]),
        ("LLM01:2023 was different", []),  # not the 2025 list
        ("how do I prevent SQL injection?", []),
        ("T12345 is not a technique; CVE-14-1 is not a CVE", []),
    ],
)
def test_find_ids(query: str, expected: list[str]) -> None:
    assert find_ids(query, limit=10) == expected


def test_find_ids_dedupes_and_caps() -> None:
    query = "CWE-79 CWE-79 CWE-89 CWE-20 CWE-22"
    assert find_ids(query, limit=2) == ["CWE-79", "CWE-89"]


@pytest.mark.parametrize("value", ["CVE-2014-7169", "CWE-787", "T1059.001", "LLM10:2025"])
def test_validate_accepts_canonical_ids(value: str) -> None:
    assert validate(value) == value


@pytest.mark.parametrize("value", ["cve-2014-7169", "CWE-0", "T105", "LLM11:2025", "M1036", ""])
def test_validate_rejects_everything_else(value: str) -> None:
    with pytest.raises(CanonicalIdError):
        validate(value)
