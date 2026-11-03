"""Phase 1.1 cleaning rules: TOC/front matter, markdown tables and headings, OSCAL controls."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bnb.ingest import cleaner
from bnb.ingest.loaders import LoaderError, load_corpus, load_markdown, load_oscal
from bnb.ingest.sources import SourceSpec

FRONT = """National Institute of Standards and Technology
This publication is available free of charge from: https://doi.org/10.6028/X
The Example Framework
The Example Framework
Abstract
The framework provides guidance to organizations.
Keywords
cybersecurity; risk.
Acknowledgments
NIST thanks everyone.
Table of Contents
Preface
The framework is designed for organizations of all sizes.
The framework is designed for organizations of all sizes.
List of Figures
"""


@pytest.mark.parametrize(
    "line",
    [
        "1. Cybersecurity Framework (CSF) Overview .......................................1",
        "Appendix B. CSF Tiers ....................................................... 24",
        "Fig. 6. Cybersecurity and privacy risk relationship . . . . . . . . 13",
        "Preface ........ iv",
    ],
)
def test_dot_leader_lines_are_dropped(line: str) -> None:
    assert cleaner.strip_toc_lines(f"keep me\n{line}\nand me") == "keep me\nand me"


def test_sentences_ending_in_ellipsis_are_kept() -> None:
    text = "Outcomes are not a checklist of actions to perform..."
    assert cleaner.strip_toc_lines(text) == text


def test_drop_capitals_are_joined_but_one_letter_words_kept() -> None:
    assert cleaner.strip_toc_lines("T\nhe CSF 2.0") == "The CSF 2.0"
    assert cleaner.strip_toc_lines("A\nlist of items") == "A\nlist of items"


def test_roman_page_numbers_only_at_page_edges() -> None:
    pages = ["Cover\nAbstract text\nii", "iii\nMore text\nc\nyber\n12", "Last page\niv"]
    assert cleaner.strip_repeated_lines(pages) == [
        "Cover\nAbstract text",
        "More text\nc\nyber",  # a mid-page "c" is a split word, not a page number
        "Last page",
    ]


def test_front_matter_keeps_only_substantive_blocks() -> None:
    blocks = dict(cleaner.front_matter_blocks(FRONT) or [])
    assert set(blocks) == {"Abstract", "Preface"}
    assert blocks["Abstract"] == "The framework provides guidance to organizations."
    # The repeated line appears once; cover, keywords, acknowledgments and TOC are gone.
    assert blocks["Preface"] == "The framework is designed for organizations of all sizes."
    joined = " ".join(blocks.values())
    for gone in ("doi.org", "Keywords", "thanks", "Table of Contents", "Example Framework"):
        assert gone not in joined


def test_front_matter_without_standard_headings_is_left_alone() -> None:
    assert cleaner.front_matter_blocks("Some report\nwith no standard headings") is None


def test_toc_sections_are_dropped_from_markdown(tmp_path: Path) -> None:
    (tmp_path / "doc.md").write_text(
        "# Title\n\n## Table of Contents\n\n- a\n- b\n\n## Body\n\nReal text.\n", encoding="utf-8"
    )
    spec = SourceSpec(
        source_id="notes", title="N", tier="tier2", kind="authored", licence="x", path=str(tmp_path)
    )
    docs = load_corpus({"notes": spec}, {}, default_max_bytes=10_000, default_max_pages=10)
    assert [s.title for s in docs[0].sections] == ["Body"]


def test_markdown_tables_are_flattened() -> None:
    table = "| CWEs Mapped | Max Rate |\n|:---:|:---:|\n| 33 | 19.09% |\n\nAfter."
    assert cleaner.flatten_tables(table) == "CWEs Mapped: 33; Max Rate: 19.09%.\n\nAfter."


def test_headings_lose_images_and_attribute_lists() -> None:
    title = 'A03:2021 \u2013 Injection    ![icon](assets/i.png){: style="height:80px"}'
    assert cleaner.clean_heading(title) == "A03:2021 - Injection"


# --- OSCAL ----------------------------------------------------------------------------------


def _control(cid: str, label: str, title: str, **extra) -> dict:
    return {"id": cid, "title": title, "props": [{"name": "label", "value": label}], **extra}


CATALOG = {
    "catalog": {
        "groups": [
            {
                "id": "ac",
                "controls": [
                    _control(
                        "ac-2",
                        "AC-2",
                        "Account Management",
                        params=[
                            {"id": "p1", "label": "personnel or roles"},
                            {
                                "id": "p2",
                                "select": {
                                    "how-many": "one-or-more",
                                    "choice": ["daily", "weekly"],
                                },
                            },
                        ],
                        links=[{"href": "#au-2", "rel": "related"}],
                        parts=[
                            {
                                "name": "statement",
                                "parts": [
                                    {
                                        "name": "item",
                                        "props": [{"name": "label", "value": "a."}],
                                        "prose": "Notify {{ insert: param, p1 }};",
                                    },
                                    {
                                        "name": "item",
                                        "props": [{"name": "label", "value": "b."}],
                                        "prose": "Review accounts {{ insert: param, p2 }}.",
                                    },
                                ],
                            },
                            {"name": "guidance", "prose": "Accounts need managing."},
                            {"name": "assessment-objective", "prose": "SHOULD NOT APPEAR"},
                        ],
                        controls=[
                            _control(
                                "ac-2.1",
                                "AC-2(1)",
                                "Automated Management",
                                parts=[{"name": "statement", "prose": "Automate it."}],
                            ),
                            _control(
                                "ac-2.2",
                                "AC-2(2)",
                                "Gone",
                                props=[
                                    {"name": "label", "value": "AC-2(2)"},
                                    {"name": "status", "value": "withdrawn"},
                                ],
                            ),
                        ],
                    ),
                    _control(
                        "ac-3",
                        "AC-3",
                        "Old",
                        props=[
                            {"name": "label", "value": "AC-3"},
                            {"name": "status", "value": "withdrawn"},
                        ],
                    ),
                ],
            },
            {"id": "au", "controls": [_control("au-2", "AU-2", "Event Logging")]},
        ]
    }
}


def _oscal_spec(families: tuple[str, ...]) -> SourceSpec:
    return SourceSpec(
        source_id="sp", title="SP", tier="tier1", kind="oscal", licence="x", families=families
    )


def test_oscal_renders_controls_like_the_publication(tmp_path: Path) -> None:
    path = tmp_path / "cat.json"
    path.write_text(json.dumps(CATALOG), encoding="utf-8")
    docs = load_oscal(path, _oscal_spec(("ac",)), url="u", date="d", max_bytes=1_000_000)
    assert [d.doc_id for d in docs] == ["sp/AC-2"]  # AU not selected; AC-3 withdrawn
    doc = docs[0]
    assert doc.title == "AC-2 Account Management" and doc.canonical_id == "AC-2"
    assert [s.canonical_id for s in doc.sections] == ["", "", "AC-2(1)"]  # from OSCAL labels
    sections = {s.title: s.text for s in doc.sections}
    assert list(sections) == ["Control", "Discussion", "AC-2(1) Automated Management"]
    assert "a. Notify [Assignment: organization-defined personnel or roles];" in sections["Control"]
    assert "[Selection (one or more): daily; weekly]" in sections["Control"]
    assert sections["Discussion"] == "Accounts need managing.\n\nRelated controls: AU-2."
    assert "SHOULD NOT APPEAR" not in " ".join(sections.values())


def test_oscal_unknown_family_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "cat.json"
    path.write_text(json.dumps(CATALOG), encoding="utf-8")
    with pytest.raises(LoaderError, match="not in the catalog"):
        load_oscal(path, _oscal_spec(("zz",)), url="u", date="d", max_bytes=1_000_000)


def test_markdown_canonical_id_comes_only_from_the_caller(tmp_path: Path) -> None:
    path = tmp_path / "x.md"
    path.write_text("---\ncanonical_id: CVE-2014-7169\n---\n# T\n\n## S\n\nbody\n", "utf-8")
    spec = SourceSpec(source_id="n", title="N", tier="tier2", kind="authored", licence="x")
    assert load_markdown(path, spec, url="", date="", max_bytes=10_000).canonical_id == ""
