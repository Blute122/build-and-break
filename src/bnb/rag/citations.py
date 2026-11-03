"""Parse ``[S#]`` citation markers and map them to retrieved chunk IDs (M2).

Accepted forms: ``[S1]``, ``[S1][S3]``, ``[S1, S3]`` and ``[S1; S3]``. A label that names no
retrieved chunk (``[S9]`` with five passages, ``[S0]``) is reported as invalid, never mapped.
Citations shown to users are rendered from our own chunk metadata, not from model text (§7.6).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

BRACKET = re.compile(r"\[\s*(S\s*\d+(?:\s*[,;]\s*S\s*\d+)*)\s*\]", re.I)
LABEL = re.compile(r"S\s*(\d+)", re.I)


@dataclass(frozen=True)
class Citations:
    valid: tuple[tuple[str, str], ...] = ()  # (label, chunk_id), first-appearance order, unique
    invalid: tuple[str, ...] = ()  # labels that point to no retrieved chunk
    markers: int = 0  # total [S#] references found

    @property
    def chunk_ids(self) -> list[str]:
        return [chunk_id for _, chunk_id in self.valid]


def parse_citations(answer: str, label_map: Mapping[str, str]) -> Citations:
    labels: list[str] = []
    for bracket in BRACKET.finditer(answer):
        labels += [f"S{int(n)}" for n in LABEL.findall(bracket.group(1))]
    valid: list[tuple[str, str]] = []
    invalid: list[str] = []
    for label in labels:
        if label in label_map:
            if (label, label_map[label]) not in valid:
                valid.append((label, label_map[label]))
        elif label not in invalid:
            invalid.append(label)
    return Citations(tuple(valid), tuple(invalid), len(labels))
