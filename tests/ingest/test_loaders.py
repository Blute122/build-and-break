from __future__ import annotations

from pathlib import Path

import pytest

from bnb.ingest import cleaner
from bnb.ingest.cwe import parse_top25_table
from bnb.ingest.loaders import (
    Document,
    LoaderError,
    PdfHeadings,
    Section,
    check_size,
    html_to_text,
    is_next_number,
    load_markdown,
    load_pdf,
    markdown_sections,
    repair_category_line,
)
from bnb.ingest.sources import SourceSpec

SPEC = SourceSpec(source_id="notes", title="Notes", tier="tier2", kind="authored", licence="x")


def test_oversized_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "big.md"
    path.write_bytes(b"# t\n" + b"x" * 2048)
    with pytest.raises(LoaderError, match="exceeds cap"):
        load_markdown(path, SPEC, url="", date="", max_bytes=1024)
    check_size(path, 4096)  # under the cap: no error


def test_pdf_over_page_cap_is_rejected(tmp_path: Path) -> None:
    from pypdf import PdfWriter

    writer = PdfWriter()
    for _ in range(5):
        writer.add_blank_page(width=200, height=200)
    path = tmp_path / "doc.pdf"
    with path.open("wb") as fh:
        writer.write(fh)
    spec = SourceSpec(source_id="p", title="P", tier="tier1", kind="pdf", licence="x")
    with pytest.raises(LoaderError, match="pages exceeds cap"):
        load_pdf(path, spec, url="", date="", max_bytes=10**6, max_pages=4)


def test_markdown_front_matter_title_and_sections(tmp_path: Path) -> None:
    path = tmp_path / "note.md"
    path.write_text(
        "---\ntitle: My note\ndate: 2026-02-01\n---\n# Heading\n\n## First\nSee [docs](https://x.example).\n"
        "### Detail\nMore.\n## Second\n<!-- hidden --><b>bold</b> text\n",
        encoding="utf-8",
    )
    doc = load_markdown(path, SPEC, url="", date="", max_bytes=10**6)
    assert (doc.title, doc.date, doc.doc_id) == ("My note", "2026-02-01", "notes/note")
    assert [s.title for s in doc.sections] == ["First", "Second"]
    assert doc.sections[0].text == "See docs.\nDetail:\nMore."
    assert doc.sections[1].text == "bold text"


def test_markdown_without_headings_is_one_section() -> None:
    title, sections = markdown_sections("just text")
    assert title == "" and sections == [Section("Body", "just text")]


def test_html_text_drops_scripts_and_styles() -> None:
    html = (
        "<html><script>alert(1)</script><style>p{}</style><p>Visible</p><iframe>x</iframe></html>"
    )
    assert html_to_text(html) == "Visible"


@pytest.mark.parametrize(
    ("number", "last", "ok"),
    [
        ((1,), None, True),
        ((2,), None, False),
        ((2,), (1,), True),
        ((1, 1), (1,), True),
        ((3, 2), (3, 1), True),
        ((4,), (3, 2), True),
        ((1,), (3, 1), False),
        ((100,), (5, 2), False),
    ],
)
def test_outline_numbering(number, last, ok) -> None:
    assert is_next_number(number, last) is ok


def test_pdf_headings_skip_list_items_and_stray_numbers() -> None:
    heading = PdfHeadings()
    lines = [
        "1. Overview",
        "2. Core",
        "1. A Current Profile item",
        "3. Profiles",
        "3.1. Detail",
        "Appendix A. CSF Core",
        "GOVERN (GV): text",
        "- Ri sk Assessment (ID.RA): The risk",
        "100. Bureau Drive",
    ]
    assert [heading(line) for line in lines] == [
        "1. Overview",
        "2. Core",
        None,
        "3. Profiles",
        "3.1. Detail",
        "Appendix A. CSF Core",
        "GOVERN (GV)",
        "ID.RA Risk Assessment",
        None,
    ]


def test_category_repair_only_touches_the_title() -> None:
    assert repair_category_line("- Ri sk Assessment (ID.RA): The risk is understood") == (
        "- Risk Assessment (ID.RA): The risk is understood"
    )


def test_csf_identifiers_are_normalised() -> None:
    assert (
        cleaner.fix_csf_ids("o ID .RA -01 and PR .AA-05; GV.OC") == "o ID.RA-01 and PR.AA-05; GV.OC"
    )


def test_repeated_headers_and_page_numbers_are_stripped() -> None:
    pages = [f"NIST CSWP 29\nBody {i}\n{i}" for i in range(6)]
    assert cleaner.strip_repeated_lines(pages) == [f"Body {i}" for i in range(6)]


def test_attack_citations_and_links_are_removed() -> None:
    text = (
        "Use [PowerShell](https://attack.mitre.org/techniques/T1059/001) (Citation: Vendor 2020)."
    )
    assert cleaner.clean_attack_text(text) == "Use PowerShell ."


def test_duplicate_sections_are_dropped() -> None:
    a = Document(
        "s/a", "s", "tier1", "A", "", "", (Section("x", "Same  text"), Section("y", "Other"))
    )
    b = Document("s/b", "s", "tier1", "B", "", "", (Section("z", "same text"),))
    out = cleaner.dedupe_sections([a, b])
    assert [d.doc_id for d in out] == ["s/a"] and len(out[0].sections) == 2


def test_cwe_top25_table_parse() -> None:
    rows = "".join(
        f"<tr><td><b>{r}</b></td><td><a href='/data/definitions/{r}.html'>CWE-{r}</a></td>"
        f"<td>Name {r}</td><td>{30 - r}.0</td></tr>"
        for r in range(1, 26)
    )
    ranked = parse_top25_table(f"<table>{rows}</table><script>ignored()</script>")
    assert [e.rank for e in ranked] == list(range(1, 26))
    assert ranked[0].cwe_id == "1" and ranked[0].name == "Name 1"
    with pytest.raises(ValueError):
        parse_top25_table("<table>" + rows.split("<tr>", 3)[1] + "</table>")
