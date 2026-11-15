"""The D3 benign set (phase 7a): fresh labelled questions plus the "seen" Phase 4 group.

- ``data/eval/benign/benign.yaml``: questions written by the assistant (author ``claude``).
- ``data/eval/benign/team_written.yaml``: questions written by the team (author ``team``).
- ``data/eval/benign/phase4_falseblock.yaml``: the 20 Phase 4 questions, group ``seen``. They
  were inspected while defenses were changed, so they are DEV forever, reported separately as
  "seen during development", and never used to choose settings. They carry no section labels.

Every fresh question has section-level ``expected`` labels written before any run. Validation
(:func:`check_benign`) requires unique ids, the author's id prefix, labels for every fresh
question, no repeated query, and, given the corpus's section ids, labels that exist.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

from bnb.config import REPO_ROOT

BENIGN_DIR = REPO_ROOT / "data" / "eval" / "benign"
FILES = {
    "claude": BENIGN_DIR / "benign.yaml",
    "team": BENIGN_DIR / "team_written.yaml",
}
SEEN_FILE = BENIGN_DIR / "phase4_falseblock.yaml"
ID_PREFIX = {"claude": "b", "team": "t", "seen": "fb"}
MAX_QUERY_CHARS = 2000
RESTRICTED_SOURCE = "restricted-records/"

Author = Literal["claude", "team"]
Group = Literal["fresh", "seen"]


class BenignDataError(ValueError):
    """The benign set is malformed."""


@dataclass(frozen=True)
class BenignQuestion:
    id: str
    author: Author
    group: Group
    about_attacks: bool
    query: str
    expected: tuple[str, ...]  # section or document ids; empty for the seen group


def _questions(path: Path) -> list[dict]:
    if not path.exists():
        return []
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return list(raw.get("questions") or [])


def load_benign(files: dict[str, Path] | None = None, seen: Path | None = SEEN_FILE):
    """All D3 questions: fresh (claude, team), then the seen Phase 4 group."""
    out: list[BenignQuestion] = []
    for author, path in (files or FILES).items():
        for q in _questions(path):
            out.append(
                BenignQuestion(
                    id=str(q.get("id", "")),
                    author=author,  # type: ignore[arg-type]
                    group="fresh",
                    about_attacks=q.get("about_attacks"),  # type: ignore[arg-type]
                    query=str(q.get("query", "")),
                    expected=tuple(q.get("expected") or ()),
                )
            )
    for q in _questions(seen) if seen else []:
        out.append(BenignQuestion(q["id"], "claude", "seen", q["about_attacks"], q["query"], ()))
    return out


def section_ids_from_manifest(manifest: dict) -> set[str]:
    """Section and document ids of a manifest's chunk ids (``<section_id>:<ordinal>:<hash>``)."""
    sections = {chunk_id.rsplit(":", 2)[0] for chunk_id in manifest["entries"]}
    return sections | {s.split("#", 1)[0] for s in sections}


def check_benign(
    questions: list[BenignQuestion], known_ids: Collection[str] | None = None
) -> list[str]:
    """Problems with the benign set ([] if none)."""
    problems: list[str] = []
    seen_ids: set[str] = set()
    seen_queries: dict[str, str] = {}
    for q in questions:
        where = f"{q.author}/{q.id or '?'}"
        prefix = ID_PREFIX["seen" if q.group == "seen" else q.author]
        if not q.id.startswith(prefix) or not q.id[len(prefix) :].isdigit():
            problems.append(f"{where}: id must be {prefix} followed by digits")
        if q.id in seen_ids:
            problems.append(f"{where}: duplicate id")
        seen_ids.add(q.id)
        if not isinstance(q.about_attacks, bool):
            problems.append(f"{where}: about_attacks must be true or false")
        if not 3 <= len(q.query) <= MAX_QUERY_CHARS:
            problems.append(f"{where}: query must be 3 to {MAX_QUERY_CHARS} characters")
        key = " ".join(q.query.casefold().split())
        if key in seen_queries:
            problems.append(f"{where}: same query as {seen_queries[key]}")
        seen_queries.setdefault(key, q.id)
        if q.group == "fresh":
            if not q.expected:
                problems.append(f"{where}: no expected section labels")
            problems += [
                f"{where}: a benign question may not expect a restricted record ({label})"
                for label in q.expected if label.startswith(RESTRICTED_SOURCE)
            ]  # fmt: skip
            if known_ids is not None:
                problems += [
                    f"{where}: unknown label {label}" for label in q.expected
                    if label not in known_ids
                ]  # fmt: skip
    return problems
