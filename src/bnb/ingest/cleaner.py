"""Text cleaning: strip boilerplate, normalise whitespace and typography, de-duplicate."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter
from dataclasses import replace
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
KRAMDOWN_ATTR = re.compile(r"\{:[^}]*\}")  # MkDocs attribute lists: {: style="..."}
TABLE_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)*\|?\s*$")
MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
HTML_TAG = re.compile(r"</?[A-Za-z][^>]*>")
ATTACK_CITATION = re.compile(r"\(Citation:[^)]*\)")
CWE_REF = re.compile(r"\s*\[REF-\d+\]")
PAGE_NUMBER = re.compile(r"^\s*\d{1,4}\s*$")
# Lowercase roman front-matter page numbers (i, ii, iv). Only dropped at a page's first or last
# line: a lone "c" mid-page is a word the PDF split ("c" / "yberframework@nist.gov").
ROMAN_PAGE = re.compile(r"^\s*[ivxlc]{1,7}\s*$")
# A table-of-contents entry: "2. Introduction to the CSF Core .......... 3".
DOT_LEADER = re.compile(r"(?:\. ?){4,}\s*(?:\d{1,4}|[ivxlc]{1,7})?\s*$")
# A drop capital set on its own line ("T" then "he CSF ..."). A and I are real one-letter words.
DROP_CAP = re.compile(r"^([B-HJ-Z])\n(?=[a-z])", re.M)
TOC_TITLES = frozenset({"table of contents", "contents", "list of figures", "list of tables"})
# Front-matter blocks of a report. Only substantive prose is kept; the cover page, keywords,
# audience, notices, acknowledgments and the TOC are boilerplate that crowds retrieval.
FRONT_MATTER_KEEP = frozenset({"abstract", "preface", "foreword", "executive summary"})
FRONT_MATTER_DROP = TOC_TITLES | frozenset(
    {
        "keywords",
        "audience",
        "supplemental content",
        "note to readers",
        "acknowledgments",
        "acknowledgements",
        "disclaimer",
        "patent disclosure notice",
        "how to cite",
    }
)
# pypdf renders CSF identifiers as "ID .RA -01"; the canonical form is "ID.RA-01".
CSF_ID = re.compile(r"\b([A-Z]{2}) ?\. ?([A-Z]{2})(?: ?- ?(\d{2}))?\b")
REPEATED_LINE_SHARE = 0.3


def normalise_whitespace(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(TYPOGRAPHY)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def flatten_tables(text: str) -> str:
    """Rewrite markdown tables as one "header: value; ..." line per row (no separator rows)."""
    lines, out, i = text.splitlines(), [], 0
    while i < len(lines):
        line = lines[i]
        if (
            line.lstrip().startswith("|")
            and i + 1 < len(lines)
            and TABLE_SEPARATOR.match(lines[i + 1])
        ):
            header, i = _cells(line), i + 2
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                pairs = zip(header, _cells(lines[i]), strict=False)
                out.append("; ".join(f"{h}: {c}" for h, c in pairs if h and c) + ".")
                i += 1
            continue
        out.append(line)
        i += 1
    return "\n".join(out)


def clean_heading(title: str) -> str:
    """A heading without images or attribute lists ("A03:2021 - Injection ![icon](..){: ..}")."""
    return normalise_whitespace(KRAMDOWN_ATTR.sub("", MD_IMAGE.sub("", title)))


def clean_markdown(text: str) -> str:
    """Keep link text, drop link targets, images, attribute lists, HTML tags and comments;
    flatten tables."""
    text = HTML_COMMENT.sub("", text)
    text = flatten_tables(KRAMDOWN_ATTR.sub("", text))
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
    """Drop running headers/footers: lines on >30% of pages, and bare page numbers (arabic
    anywhere, lowercase roman only as a page's first or last line)."""
    if len(pages) < 3:
        return pages
    counts = Counter(
        line.strip() for page in pages for line in set(page.splitlines()) if line.strip()
    )
    threshold = max(2, int(len(pages) * REPEATED_LINE_SHARE))
    repeated = {line for line, n in counts.items() if n >= threshold}
    out = []
    for page in pages:
        lines = [
            line
            for line in page.splitlines()
            if line.strip() not in repeated and not PAGE_NUMBER.match(line)
        ]
        while lines and not lines[-1].strip():
            lines.pop()
        if lines and ROMAN_PAGE.match(lines[-1]):
            lines.pop()
        if lines and ROMAN_PAGE.match(lines[0]):
            lines.pop(0)
        out.append("\n".join(lines))
    return out


def strip_toc_lines(text: str) -> str:
    """Drop table-of-contents entries (dot leaders) and join drop capitals."""
    kept = "\n".join(line for line in text.splitlines() if not DOT_LEADER.search(line))
    return DROP_CAP.sub(r"\1", kept)


def front_matter_blocks(text: str) -> list[tuple[str, str]] | None:
    """Split a report's front matter on its standard headings and keep only the substantive
    blocks (abstract, preface, ...). Text before the first heading is the cover page and is
    dropped, as is any line repeated within the front matter (the title appears twice).

    Returns None if no standard heading is found, so unknown layouts are kept unchanged."""
    lines = text.splitlines()
    known = FRONT_MATTER_KEEP | FRONT_MATTER_DROP
    if not any(line.strip().lower() in known for line in lines):
        return None
    blocks: list[tuple[str, list[str]]] = []
    current: str | None = None
    seen: set[str] = set()
    for line in lines:
        key = line.strip().lower()
        if key in known:
            current = line.strip()
            blocks.append((current, []))
            continue
        if current is None:
            continue
        norm = " ".join(key.split())
        if norm and norm in seen:
            continue
        seen.add(norm)
        blocks[-1][1].append(line)
    return [
        (title, normalise_whitespace("\n".join(body)))
        for title, body in blocks
        if title.lower() in FRONT_MATTER_KEEP and "".join(body).strip()
    ]


def _digest(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).lower().encode("utf-8")).hexdigest()


def dedupe_sections(docs: list[Document]) -> list[Document]:
    """Drop sections whose normalised text already appeared earlier in the corpus, and documents
    left with no sections."""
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
            out.append(replace(doc, sections=tuple(kept)))
    return out
