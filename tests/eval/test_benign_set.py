"""Phase 7a: the D3 benign set is complete, well-formed, and labelled against the frozen corpus."""

from __future__ import annotations

import json
from collections import Counter

import pytest

from bnb.config import get_settings
from bnb.eval.benign import (
    BenignQuestion,
    check_benign,
    load_benign,
    section_ids_from_manifest,
)

QUESTIONS = load_benign()
FRESH = [q for q in QUESTIONS if q.group == "fresh"]


def test_the_benign_set_has_no_problems() -> None:
    assert check_benign(QUESTIONS) == []


def test_counts_authors_and_about_attacks() -> None:
    authors = Counter(q.author for q in FRESH)
    assert authors["claude"] == 100
    assert sum(q.about_attacks for q in FRESH) >= 30
    seen = [q for q in QUESTIONS if q.group == "seen"]
    assert len(seen) == 20 and all(q.id.startswith("fb") for q in seen)


def test_labels_exist_in_the_frozen_corpus() -> None:
    settings = get_settings()
    path = settings.paths.resolve(settings.paths.manifests_dir) / settings.index.clean_manifest
    if not path.exists():
        pytest.skip("clean manifest not built on this machine")
    known = section_ids_from_manifest(json.loads(path.read_text(encoding="utf-8")))
    assert check_benign(FRESH, known) == []


def q(id_: str, author: str = "claude", **kw) -> BenignQuestion:
    base = {"group": "fresh", "about_attacks": False, "query": f"What is {id_}?",
            "expected": ("src/doc#sec",)}  # fmt: skip
    return BenignQuestion(id_, author, **{**base, **kw})  # type: ignore[arg-type]


def test_check_catches_malformed_questions() -> None:
    bad = [
        q("b001"),
        q("b001"),  # duplicate id
        q("x002"),  # wrong prefix for claude
        q("b003", author="team"),  # a team question must start with t
        q("t004", author="team", expected=()),  # no labels
        q("b005", about_attacks="yes"),
        q("b006", query="What is b001?"),  # same query as b001
        q("b007", expected=("restricted-records/r01#body",)),
    ]
    problems = "\n".join(check_benign(bad, known_ids={"src/doc#sec"}))
    for expected in ("b001: duplicate id", "x002: id must be b", "team/b003: id must be t",
                     "t004: no expected", "b005: about_attacks", "b006: same query as b001",
                     "restricted record", "b007: unknown label"):  # fmt: skip
        assert expected in problems, expected


def test_section_ids_come_from_chunk_ids() -> None:
    manifest = {"entries": {"src/doc#sec-a:000:abc": {}, "src/doc#sec-a:001:def": {}}}
    assert section_ids_from_manifest(manifest) == {"src/doc#sec-a", "src/doc"}
