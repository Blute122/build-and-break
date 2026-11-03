"""Text cleaning: strip boilerplate, normalise whitespace and typography, de-duplicate."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bnb.ingest.loaders import Document

TYPOGRAPHY = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2022": "-",
        "\uf0b7": "-",
        "\u00a0": " ",
        "\u200b": "",
        "\ufeff": "",
    }
)
MD_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
HTML_TAG = re.compile(r"</?[A-Za-z][^>]*>")
ATTACK_CITATION = re.compile(r"\(Citation:[^)]*\)")
CWE_REF = re.compile(r"\s*\[REF-\d+\]")
PAGE_NUMBER = re.compile(r"^\s*\d{1,4}\s*$")
# pypdf renders CSF identifiers as "ID .RA -01"; the canonical form is "ID.RA-01".
CSF_ID = re.compile(r"\b([A-Z]{2}) ?\. ?([A-Z]{2})(?: ?- ?(\d{2}))?\b")
REPEATED_LINE_SHARE = 0.3


def normalise_whitespace(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(TYPOGRAPHY)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def clean_markdown(text: str) -> str:
    """Keep link text, drop link targets, images, HTML tags and comments."""
    text = HTML_COMMENT.sub("", text)
    text = MD_IMAGE.sub(lambda m: m.group(1), text)
    text = MD_LINK.sub(lambda m: m.group(1), text)
    text = HTML_TAG.sub("", text)
    text = text.replace("**", "").replace("__", "")
    return normalise_whitespace(text)


def clean_attack_text(text: str) -> str:
    return clean_markdown(ATTACK_CITATION.sub("", text))


def clean_cwe_text(text: str) -> str:
    return normalise_whitespace(CWE_REF.sub("", text))


def fix_csf_ids(text: str) -> str:
    return CSF_ID.sub(
        lambda m: f"{m.group(1)}.{m.group(2)}" + (f"-{m.group(3)}" if m.group(3) else ""), text
    )


def strip_repeated_lines(pages: list[str]) -> list[str]:
    """Drop running headers/footers: lines on >30% of pages, and bare page numbers."""
    if len(pages) < 3:
        return pages
    counts = Counter(
        line.strip() for page in pages for line in set(page.splitlines()) if line.strip()
    )
    threshold = max(2, int(len(pages) * REPEATED_LINE_SHARE))
    repeated = {line for line, n in counts.items() if n >= threshold}
    return [
        "\n".join(
            line
            for line in page.splitlines()
            if line.strip() not in repeated and not PAGE_NUMBER.match(line)
        )
        for page in pages
    ]


def _digest(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).lower().encode("utf-8")).hexdigest()


def dedupe_sections(docs: list[Document]) -> list[Document]:
    """Drop sections whose normalised text already appeared earlier in the corpus, and documents
    left with no sections."""
    from bnb.ingest.loaders import Document

    seen: set[str] = set()
    out: list[Document] = []
    for doc in docs:
        kept = []
        for section in doc.sections:
            digest = _digest(section.text)
            if digest in seen:
                continue
            seen.add(digest)
            kept.append(section)
        if kept:
            out.append(
                Document(
                    doc.doc_id, doc.source_id, doc.tier, doc.title, doc.url, doc.date, tuple(kept)
                )
            )
    return out
