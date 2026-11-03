from __future__ import annotations

import re
from itertools import pairwise

import pytest

from bnb.ingest.chunker import Chunker, assert_unique_ids, chunk_id, section_id, sha256_text
from bnb.ingest.loaders import Document, Section


def word_count(text: str) -> int:
    """Stand-in tokenizer for unit tests: one token per word or punctuation mark."""
    return len(re.findall(r"\w+|[^\w\s]", text))


def make_doc(body: str, *, title: str = "Doc title", section: str = "Intro") -> Document:
    return Document(
        "src/doc",
        "src",
        "tier1",
        title,
        "https://example.com/doc",
        "2026-01-01",
        (Section(section, body),),
    )


LONG = " ".join(f"Sentence number {i} talks about access control and logging." for i in range(400))


def test_chunk_ids_are_stable_across_runs() -> None:
    chunker = Chunker(word_count, max_tokens=200, overlap_tokens=20)
    first = [c.chunk_id for c in chunker.chunk(make_doc(LONG))]
    second = [c.chunk_id for c in chunker.chunk(make_doc(LONG))]
    assert first == second and len(first) > 3


def test_chunk_id_encodes_source_section_ordinal_and_content_hash() -> None:
    chunks = Chunker(word_count, max_tokens=200, overlap_tokens=20).chunk(make_doc(LONG))
    for ordinal, c in enumerate(chunks):
        assert c.chunk_id == chunk_id("src/doc#intro", ordinal, sha256_text(c.text))
        assert c.chunk_id.startswith("src/doc#intro:") and c.sha256 == sha256_text(c.text)


def test_changing_text_changes_only_affected_ids() -> None:
    chunker = Chunker(word_count, max_tokens=200, overlap_tokens=20)
    before = chunker.chunk(make_doc(LONG))
    after = chunker.chunk(make_doc(LONG.replace("Sentence number 399", "Sentence number 999")))
    assert before[0].chunk_id == after[0].chunk_id
    assert before[-1].chunk_id != after[-1].chunk_id


def test_every_chunk_fits_the_budget_including_its_header() -> None:
    chunks = Chunker(word_count, max_tokens=150, overlap_tokens=16).chunk(make_doc(LONG))
    assert all(word_count(c.text) <= 150 for c in chunks)
    assert all(c.text.startswith("Doc title - Intro\n") for c in chunks)
    assert all(c.tokens == word_count(c.text) for c in chunks)


def test_consecutive_chunks_overlap() -> None:
    chunks = Chunker(word_count, max_tokens=200, overlap_tokens=30).chunk(make_doc(LONG))
    for a, b in pairwise(chunks):
        tail = a.text.split("\n", 1)[1].split()[-5:]
        assert " ".join(tail) in b.text


def test_very_long_title_is_shortened_not_dropped() -> None:
    chunks = Chunker(word_count, max_tokens=200, overlap_tokens=20).chunk(
        make_doc("short body", title="word " * 300)
    )
    assert len(chunks) == 1 and word_count(chunks[0].text) <= 200


def test_section_id_slug() -> None:
    assert (
        section_id("owasp/LLM01", "Types of Prompt Injection!")
        == "owasp/LLM01#types-of-prompt-injection"
    )


def test_duplicate_ids_are_rejected() -> None:
    chunks = Chunker(word_count, max_tokens=200, overlap_tokens=20).chunk(make_doc("same text"))
    with pytest.raises(Exception, match="duplicate"):
        assert_unique_ids(chunks + chunks)
