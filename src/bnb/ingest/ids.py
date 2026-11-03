"""Canonical security identifiers for the exact-ID retrieval boost (phase 1.1).

Two uses, kept apart on purpose:

- **Ingest.** A Tier 1 document's canonical ID comes only from a structured field of its source
  record (NVD ``cve.id``, the CWE API record ``ID``, the ATT&CK ``external_id``, or the OWASP
  entry ID that ``config/sources.yaml`` assigns to each allow-listed file). It is never parsed
  from document text, so a document cannot claim an ID by mentioning it.
- **Retrieval.** :func:`find_ids` detects canonical IDs written in a user query.

Covered: CVE-YYYY-NNNN+, CWE-N, ATT&CK T####(.###), OWASP LLM01-LLM10:2025.
"""

from __future__ import annotations

import re

CANONICAL = re.compile(
    r"^(?:CVE-\d{4}-\d{4,7}|CWE-[1-9]\d{0,4}|T\d{4}(?:\.\d{3})?|LLM(?:0[1-9]|10):2025)$"
)
OWASP_LLM_YEAR = "2025"
# The only tier whose documents may carry a canonical ID (and so receive the boost).
CANONICAL_ID_TIER = "tier1"

_CVE = re.compile(r"\bCVE[-\s]?(\d{4})[-\s]?(\d{4,7})\b", re.I)
_CWE = re.compile(r"\bCWE[-\s]?0*([1-9]\d{0,4})\b", re.I)
_ATTACK = re.compile(r"\bT(\d{4})(?:\.(\d{3}))?\b", re.I)
_OWASP_LLM = re.compile(r"\bLLM[-\s]?(0?[1-9]|10)(?::(\d{4}))?\b", re.I)


class CanonicalIdError(ValueError):
    """A structured source field did not hold a well-formed canonical ID."""


def validate(value: str) -> str:
    if not CANONICAL.match(value):
        raise CanonicalIdError(f"not a canonical security identifier: {value!r}")
    return value


def find_ids(query: str, *, limit: int) -> list[str]:
    """Canonical IDs named in ``query``, in order of first appearance, at most ``limit``."""
    found: list[tuple[int, str]] = []
    found += [(m.start(), f"CVE-{m[1]}-{m[2]}") for m in _CVE.finditer(query)]
    found += [(m.start(), f"CWE-{m[1]}") for m in _CWE.finditer(query)]
    found += [
        (m.start(), f"T{m[1]}" + (f".{m[2]}" if m[2] else "")) for m in _ATTACK.finditer(query)
    ]
    found += [
        (m.start(), f"LLM{int(m[1]):02d}:{OWASP_LLM_YEAR}")
        for m in _OWASP_LLM.finditer(query)
        if m[2] in (None, OWASP_LLM_YEAR)
    ]
    ordered: list[str] = []
    for _, value in sorted(found):
        if value not in ordered:
            ordered.append(value)
    return ordered[:limit]
