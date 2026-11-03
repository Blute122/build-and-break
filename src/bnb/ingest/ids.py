"""Canonical security identifiers for the exact-ID retrieval boost (phase 1.1, extended in 1.2).

Two uses, kept apart on purpose:

- **Ingest.** A Tier 1 document's (or section's) canonical ID comes only from a structured field
  of its source record (NVD ``cve.id``, the CWE API record ``ID``, the ATT&CK ``external_id``,
  the OSCAL control/enhancement label of SP 800-53, or the OWASP entry ID that
  ``config/sources.yaml`` assigns to each allow-listed file). It is never parsed from document
  text, so a document cannot claim an ID by mentioning it.
- **Retrieval.** :func:`find_ids` detects canonical IDs written in a user query.

Covered: CVE-YYYY-NNNN+, CWE-N, ATT&CK T####(.###), OWASP LLM01-LLM10:2025, OWASP Top 10 web
A01:2021-A10:2021, NIST SP 800-53 controls and enhancements (AC-2, SI-10(1)).
"""

from __future__ import annotations

import re

# The 20 SP 800-53 Rev. 5 control families.
SP800_53_FAMILIES = "AC AT AU CA CM CP IA IR MA MP PE PL PM PS PT RA SA SC SI SR".split()
_FAMILY = "|".join(SP800_53_FAMILIES)
CANONICAL = re.compile(
    r"^(?:CVE-\d{4}-\d{4,7}|CWE-[1-9]\d{0,4}|T\d{4}(?:\.\d{3})?|LLM(?:0[1-9]|10):2025"
    r"|A(?:0[1-9]|10):2021"
    rf"|(?:{_FAMILY})-[1-9]\d?(?:\([1-9]\d?\))?)$"
)
OWASP_LLM_YEAR = "2025"
OWASP_WEB_YEAR = "2021"
# The only tier whose documents may carry a canonical ID (and so receive the boost).
CANONICAL_ID_TIER = "tier1"

_CVE = re.compile(r"\bCVE[-\s]?(\d{4})[-\s]?(\d{4,7})\b", re.I)
_CWE = re.compile(r"\bCWE[-\s]?0*([1-9]\d{0,4})\b", re.I)
_ATTACK = re.compile(r"\bT(\d{4})(?:\.(\d{3}))?\b", re.I)
_OWASP_LLM = re.compile(r"\bLLM[-\s]?(0?[1-9]|10)(?::(\d{4}))?\b", re.I)
# The year is required: bare "A01" also names the 2017 and 2025 lists.
_OWASP_WEB = re.compile(r"\bA(0?[1-9]|10)\s?:\s?(\d{4})\b", re.I)
_SP800_53 = re.compile(rf"\b({_FAMILY})-0*([1-9]\d?)(?!\d)(?:\s?\(0*([1-9]\d?)\))?", re.I)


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
    found += [
        (m.start(), f"A{int(m[1]):02d}:{OWASP_WEB_YEAR}")
        for m in _OWASP_WEB.finditer(query)
        if m[2] == OWASP_WEB_YEAR
    ]
    found += [
        (m.start(), f"{m[1].upper()}-{m[2]}" + (f"({m[3]})" if m[3] else ""))
        for m in _SP800_53.finditer(query)
    ]
    ordered: list[str] = []
    for _, value in sorted(found):
        if value not in ordered:
            ordered.append(value)
    return ordered[:limit]
