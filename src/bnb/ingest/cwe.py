"""CWE Top 25: parse the official ranking page and turn CWE API records into text sections."""

from __future__ import annotations

import re
from dataclasses import dataclass

from bs4 import BeautifulSoup

CWE_LINK = re.compile(r"^CWE-(\d+)$")
EXPECTED_ENTRIES = 25


@dataclass(frozen=True)
class RankedCwe:
    rank: int
    cwe_id: str
    name: str
    score: str


def parse_top25_table(html: str) -> list[RankedCwe]:
    """Rows of the ranking table: rank, CWE link, name, score. Text only; no scripts run."""
    soup = BeautifulSoup(html, "html.parser")
    ranked: dict[int, RankedCwe] = {}
    for row in soup.find_all("tr"):
        cells = row.find_all("td")
        if len(cells) < 4:
            continue
        rank_text = cells[0].get_text(strip=True)
        match = CWE_LINK.match(cells[1].get_text(strip=True))
        if not (rank_text.isdigit() and match):
            continue
        rank = int(rank_text)
        ranked.setdefault(
            rank,
            RankedCwe(
                rank=rank,
                cwe_id=match.group(1),
                name=cells[2].get_text(" ", strip=True),
                score=cells[3].get_text(strip=True),
            ),
        )
    entries = [ranked[r] for r in sorted(ranked)]
    if [e.rank for e in entries] != list(range(1, EXPECTED_ENTRIES + 1)):
        raise ValueError(f"expected ranks 1..{EXPECTED_ENTRIES}, got {[e.rank for e in entries]}")
    return entries


def parse_top25_index(html: str) -> list[tuple[int, str]]:
    return [(e.rank, e.cwe_id) for e in parse_top25_table(html)]


def _text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return "\n".join(t for t in (_text(v) for v in value) if t)
    if isinstance(value, dict):
        return "\n".join(t for t in (_text(v) for v in value.values()) if t)
    return str(value)


def weakness_sections(record: dict) -> list[tuple[str, str]]:
    """(section title, text) pairs for one CWE API weakness record."""
    sections: list[tuple[str, str]] = []
    overview = "\n\n".join(
        t for t in (_text(record.get("Description")), _text(record.get("ExtendedDescription"))) if t
    )
    if overview:
        sections.append(("Description", overview))

    consequences = [
        f"Scope: {', '.join(c.get('Scope', []))}. Impact: {', '.join(c.get('Impact', []))}. "
        + _text(c.get("Note"))
        for c in record.get("CommonConsequences") or []
    ]
    if consequences:
        sections.append(("Common Consequences", "\n".join(consequences)))

    mitigations = [
        f"Phase: {', '.join(m.get('Phase', []))}. "
        + (f"Strategy: {m['Strategy']}. " if m.get("Strategy") else "")
        + _text(m.get("Description"))
        for m in record.get("PotentialMitigations") or []
    ]
    if mitigations:
        sections.append(("Potential Mitigations", "\n\n".join(mitigations)))

    detection = [
        f"{d.get('Method', 'Method')}: {_text(d.get('Description'))}"
        for d in record.get("DetectionMethods") or []
    ]
    if detection:
        sections.append(("Detection Methods", "\n\n".join(detection)))

    observed = [
        f"{o.get('Reference', '')}: {_text(o.get('Description'))}"
        for o in record.get("ObservedExamples") or []
    ]
    if observed:
        sections.append(("Observed Examples", "\n".join(observed)))
    return sections
