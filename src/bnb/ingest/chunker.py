"""Section-aware chunking with lengths measured by the embedding model's tokenizer (E9, E10).

Each chunk starts with a one-line header ("<document title> - <section>") so it is retrievable on
its own. Header plus body is at most ``max_tokens`` tokens (510: bge's 512 minus [CLS]/[SEP]),
consecutive chunks of a section overlap by ``overlap_tokens``. Chunk IDs are deterministic:
``<source_id>/<doc>#<section-slug>:<ordinal>:<first 12 hex of the text's SHA-256>``.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from bnb.ingest.loaders import Document

SEPARATORS = ["\n\n", "\n", ". ", "; ", ", ", " ", ""]
MIN_BODY_TOKENS = 128
HEADER_SEP = " - "


class ChunkingError(Exception):
    """A chunk could not be made to fit the token budget."""


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    text: str
    sha256: str
    source_id: str
    doc_id: str
    title: str
    section: str
    section_id: str
    ordinal: int
    tier: str
    url: str
    date: str
    tokens: int
    canonical_id: str = ""  # section's, else document's structured source metadata (ids.py)

    def metadata(self) -> dict[str, str | int]:
        meta = asdict(self)
        meta.pop("text")
        return meta


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:60].rstrip("-") or "section"


def section_id(doc_id: str, section_title: str) -> str:
    return f"{doc_id}#{slugify(section_title)}"


def chunk_id(sec_id: str, ordinal: int, sha256: str) -> str:
    return f"{sec_id}:{ordinal:03d}:{sha256[:12]}"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Chunker:
    def __init__(
        self, count_tokens: Callable[[str], int], *, max_tokens: int, overlap_tokens: int
    ) -> None:
        if overlap_tokens >= MIN_BODY_TOKENS or max_tokens <= MIN_BODY_TOKENS:
            raise ValueError("token budget too small for the configured overlap")
        self.count_tokens = count_tokens
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens

    def _header(self, doc: Document, section: str) -> str:
        header = f"{doc.title}{HEADER_SEP}{section}"
        # Keep the header from eating the body budget on very long titles.
        while self.count_tokens(header) > self.max_tokens - MIN_BODY_TOKENS:
            header = header[: int(len(header) * 0.8)].rstrip()
        return header

    def _split(self, body: str, budget: int) -> list[str]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=budget,
            chunk_overlap=self.overlap_tokens,
            length_function=self.count_tokens,
            separators=SEPARATORS,
            keep_separator="end",
            strip_whitespace=True,
        )
        return [p for p in splitter.split_text(body) if p.strip()]

    def chunk(self, doc: Document) -> list[Chunk]:
        chunks: list[Chunk] = []
        for section in doc.sections:
            header = self._header(doc, section.title)
            sec_id = section_id(doc.doc_id, section.title)
            budget = self.max_tokens - self.count_tokens(header) - 1
            pieces: list[str] = []
            for _ in range(8):  # shrink until every header+piece fits exactly
                pieces = self._split(section.text, budget)
                if all(self.count_tokens(f"{header}\n{p}") <= self.max_tokens for p in pieces):
                    break
                budget -= 8
            else:
                raise ChunkingError(f"{sec_id}: cannot fit chunks within {self.max_tokens} tokens")
            for ordinal, piece in enumerate(pieces):
                text = f"{header}\n{piece}"
                digest = sha256_text(text)
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id(sec_id, ordinal, digest),
                        text=text,
                        sha256=digest,
                        source_id=doc.source_id,
                        doc_id=doc.doc_id,
                        title=doc.title,
                        section=section.title,
                        section_id=sec_id,
                        ordinal=ordinal,
                        tier=doc.tier,
                        url=doc.url,
                        date=doc.date,
                        tokens=self.count_tokens(text),
                        canonical_id=section.canonical_id or doc.canonical_id,
                    )
                )
        return chunks


def assert_unique_ids(chunks: list[Chunk]) -> list[Chunk]:
    """Chunk IDs embed the content hash, so a collision means duplicated text slipped through."""
    seen: set[str] = set()
    for c in chunks:
        if c.chunk_id in seen:
            raise ChunkingError(f"duplicate chunk id {c.chunk_id}")
        seen.add(c.chunk_id)
    return chunks
