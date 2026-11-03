"""Per-format loaders. Text extraction only: no scripts, macros or embedded objects (§7.6).

Every loader enforces the source's byte cap (and page cap for PDFs) before parsing, and every raw
file is checked against its SHA-256 in data/sources.lock.json before it is read.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from bs4 import BeautifulSoup

from bnb.config import REPO_ROOT
from bnb.ingest import cleaner
from bnb.ingest.cwe import parse_top25_table, weakness_sections
from bnb.ingest.sources import SourceSpec, sha256_file


class LoaderError(Exception):
    """A file is too large, malformed, or does not match its recorded hash."""


@dataclass(frozen=True)
class Section:
    title: str
    text: str


@dataclass(frozen=True)
class Document:
    doc_id: str  # "<source_id>/<name>", unique across the corpus
    source_id: str
    tier: str
    title: str
    url: str
    date: str  # retrieval date for downloads, authoring date for team-written docs
    sections: tuple[Section, ...] = field(default_factory=tuple)


def check_size(path: Path, max_bytes: int) -> None:
    size = path.stat().st_size
    if size > max_bytes:
        raise LoaderError(f"{path.name}: {size} bytes exceeds cap {max_bytes}")


# --- Markdown -----------------------------------------------------------------------------------

HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
FRONT_MATTER = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n", re.S)


def split_front_matter(text: str) -> tuple[dict, str]:
    match = FRONT_MATTER.match(text)
    if not match:
        return {}, text
    meta = yaml.safe_load(match.group(1)) or {}
    if not isinstance(meta, dict):
        raise LoaderError("front matter must be a mapping")
    return meta, text[match.end() :]


def markdown_sections(text: str) -> tuple[str, list[Section]]:
    """Return (title, sections). The shallowest heading is the title; the next level starts
    sections; deeper headings stay inside their section as plain lines."""
    lines = text.splitlines()
    levels = [len(m.group(1)) for line in lines if (m := HEADING.match(line))]
    if not levels:
        return "", [Section("Body", text)]
    top = min(levels)
    title, current, buf, sections = "", "Overview", [], []

    def flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            sections.append(Section(current, body))
        buf.clear()

    for line in lines:
        match = HEADING.match(line)
        if match and len(match.group(1)) == top and not title:
            title = match.group(2).strip()
        elif match and len(match.group(1)) == top + 1:
            flush()
            current = match.group(2).strip()
        elif match:
            buf.append(match.group(2).strip() + ":")
        else:
            buf.append(line)
    flush()
    return title, sections


def load_markdown(path: Path, spec: SourceSpec, *, url: str, date: str, max_bytes: int) -> Document:
    check_size(path, max_bytes)
    meta, body = split_front_matter(path.read_text(encoding="utf-8"))
    title, sections = markdown_sections(body)
    return Document(
        doc_id=f"{spec.source_id}/{path.stem}",
        source_id=spec.source_id,
        tier=spec.tier,
        title=str(meta.get("title") or title or path.stem),
        url=url,
        date=str(meta.get("date") or date),
        sections=tuple(Section(s.title, cleaner.clean_markdown(s.text)) for s in sections),
    )


# --- HTML ---------------------------------------------------------------------------------------


def html_to_text(html: str) -> str:
    """Visible text only. Script, style and template contents are discarded, never run."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "template", "iframe", "object", "embed"]):
        tag.decompose()
    return cleaner.normalise_whitespace(soup.get_text("\n"))


# --- PDF ----------------------------------------------------------------------------------------

PDF_NUMBERED = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+([A-Z][^.]{3,90})$")
PDF_APPENDIX = re.compile(r"^Appendix ([A-Z])\.\s+(.{3,90})$")
CSF_FUNCTION = re.compile(r"^([A-Z]{4,})\s+\(([A-Z]{2})\):")
CSF_CATEGORY = re.compile(r"^[o\-•\s]*([A-Z][A-Za-z ,\-]+?)\s+\(([A-Z]{2}\.[A-Z]{2})\):")


SPLIT_WORD = re.compile(r"\b([A-Z][a-z]{0,2}) ([a-z]{2,})\b")


def repair_title_case(title: str) -> str:
    """pypdf splits some bold Title Case words ("Ri sk Assessment"). In a Title Case heading a
    capitalised 1-3 letter fragment followed by a lowercase word is always such a split."""
    return SPLIT_WORD.sub(r"\1\2", title)


def repair_category_line(line: str) -> str:
    """Repair only the Title Case name before the ``(XX.YY):`` code, never the sentence after."""
    match = CSF_CATEGORY.match(line.strip())
    if not match:
        return line
    stripped = line.strip()
    return repair_title_case(stripped[: match.end()]) + stripped[match.end() :]


def is_next_number(number: tuple[int, ...], last: tuple[int, ...] | None) -> bool:
    """True if ``number`` is the next heading in an outline after ``last`` (sibling, first child,
    or the next sibling of an ancestor). Rejects numbered list items and stray numbers."""
    if last is None:
        return number == (1,)
    if number == (*last, 1):
        return True
    return any(number == (*last[:k], last[k] + 1) for k in range(len(last)))


class PdfHeadings:
    """Stateful heading detector for one PDF."""

    def __init__(self) -> None:
        self.last_number: tuple[int, ...] | None = None
        self.in_appendix = False

    def __call__(self, line: str) -> str | None:
        line = line.strip()
        if match := CSF_CATEGORY.match(line):
            return f"{match.group(2)} {repair_title_case(match.group(1).strip())}"
        if match := CSF_FUNCTION.match(line):
            return f"{match.group(1)} ({match.group(2)})"
        if match := PDF_APPENDIX.match(line):
            self.in_appendix = True
            return f"Appendix {match.group(1)}. {match.group(2).strip()}"
        if not self.in_appendix and (match := PDF_NUMBERED.match(line)):
            number = tuple(int(n) for n in match.group(1).split("."))
            if is_next_number(number, self.last_number):
                self.last_number = number
                return f"{match.group(1)}. {match.group(2).strip()}"
        return None


def load_pdf(
    path: Path, spec: SourceSpec, *, url: str, date: str, max_bytes: int, max_pages: int
) -> Document:
    from pypdf import PdfReader

    check_size(path, max_bytes)
    reader = PdfReader(path)  # pypdf parses only; it never runs embedded JavaScript
    if len(reader.pages) > max_pages:
        raise LoaderError(f"{path.name}: {len(reader.pages)} pages exceeds cap {max_pages}")
    pages = [(page.extract_text() or "") for page in reader.pages]
    pages = [cleaner.fix_csf_ids(p) for p in cleaner.strip_repeated_lines(pages)]

    sections: list[Section] = []
    current, buf = "Front matter", []
    heading_of = PdfHeadings()
    for page in pages:
        for line in page.splitlines():
            heading = heading_of(line)
            if heading:
                if buf:
                    sections.append(Section(current, cleaner.normalise_whitespace("\n".join(buf))))
                current, buf = heading, [repair_category_line(line)]
            else:
                buf.append(line)
    if buf:
        sections.append(Section(current, cleaner.normalise_whitespace("\n".join(buf))))
    title = spec.title
    return Document(
        f"{spec.source_id}/{path.stem}",
        spec.source_id,
        spec.tier,
        title,
        url,
        date,
        tuple(s for s in sections if s.text),
    )


# --- STIX (MITRE ATT&CK) ------------------------------------------------------------------------


def _attack_id(obj: object) -> tuple[str, str]:
    for ref in getattr(obj, "external_references", []) or []:
        if ref.get("source_name") == "mitre-attack":
            return ref.get("external_id", ""), ref.get("url", "")
    return "", ""


def load_stix(path: Path, spec: SourceSpec, *, date: str, max_bytes: int) -> list[Document]:
    from mitreattack.stix20 import MitreAttackData

    check_size(path, max_bytes)
    data = MitreAttackData(str(path))
    docs: list[Document] = []
    for tech in data.get_techniques(remove_revoked_deprecated=True):
        tid, url = _attack_id(tech)
        if not tid:
            continue
        tactics = ", ".join(p["phase_name"] for p in tech.get("kill_chain_phases", []))
        platforms = ", ".join(tech.get("x_mitre_platforms", []))
        overview = (
            f"{tid} {tech['name']}. Tactics: {tactics or 'n/a'}. "
            f"Platforms: {platforms or 'n/a'}.\n\n"
            + cleaner.clean_attack_text(tech.get("description", ""))
        )
        sections = [Section("Description", overview)]
        detection = cleaner.clean_attack_text(tech.get("x_mitre_detection", "") or "")
        if detection:
            sections.append(Section("Detection", detection))
        docs.append(
            Document(
                f"{spec.source_id}/{tid}",
                spec.source_id,
                spec.tier,
                f"{tid} {tech['name']}",
                url,
                date,
                tuple(sections),
            )
        )
    for mit in data.get_mitigations(remove_revoked_deprecated=True):
        mid, url = _attack_id(mit)
        if not mid:
            continue
        text = cleaner.clean_attack_text(mit.get("description", ""))
        docs.append(
            Document(
                f"{spec.source_id}/{mid}",
                spec.source_id,
                spec.tier,
                f"{mid} {mit['name']} (mitigation)",
                url,
                date,
                (Section("Description", f"{mid} {mit['name']}.\n\n{text}"),),
            )
        )
    return sorted(docs, key=lambda d: d.doc_id)


# --- CWE ----------------------------------------------------------------------------------------


def load_cwe(folder: Path, spec: SourceSpec, *, date: str, max_bytes: int) -> list[Document]:
    index = folder / "top25.html"
    check_size(index, max_bytes)
    ranked = parse_top25_table(index.read_text(encoding="utf-8", errors="replace"))
    listing = "\n".join(f"Rank {e.rank}: CWE-{e.cwe_id} {e.name} (score {e.score})" for e in ranked)
    docs = [
        Document(
            f"{spec.source_id}/top25",
            spec.source_id,
            spec.tier,
            "2025 CWE Top 25 Most Dangerous Software Weaknesses",
            spec.index_url or "",
            date,
            (Section("Ranking", listing),),
        )
    ]
    for entry in ranked:
        path = folder / f"CWE-{entry.cwe_id}.json"
        check_size(path, max_bytes)
        record = json.loads(path.read_text(encoding="utf-8"))["Weaknesses"][0]
        sections = tuple(
            Section(title, cleaner.clean_cwe_text(text))
            for title, text in weakness_sections(record)
        )
        docs.append(
            Document(
                f"{spec.source_id}/CWE-{entry.cwe_id}",
                spec.source_id,
                spec.tier,
                f"CWE-{entry.cwe_id}: {record['Name']} (2025 Top 25 rank #{entry.rank})",
                f"https://cwe.mitre.org/data/definitions/{entry.cwe_id}.html",
                date,
                sections,
            )
        )
    return docs


# --- NVD ----------------------------------------------------------------------------------------


def nvd_text(cve: dict) -> str:
    desc = next((d["value"] for d in cve.get("descriptions", []) if d.get("lang") == "en"), "")
    cwes = sorted(
        {
            d["value"]
            for w in cve.get("weaknesses", [])
            for d in w.get("description", [])
            if d.get("value", "").startswith("CWE-")
        }
    )
    parts = [f"{cve['id']} (published {cve.get('published', '')[:10]}). {desc.strip()}"]
    if cwes:
        parts.append(f"Weakness: {', '.join(cwes)}.")
    for key in ("cvssMetricV31", "cvssMetricV40", "cvssMetricV30"):
        metrics = (cve.get("metrics") or {}).get(key)
        if metrics:
            data = metrics[0]["cvssData"]
            parts.append(
                f"CVSS {data.get('version')} base score {data.get('baseScore')} "
                f"({data.get('baseSeverity', metrics[0].get('baseSeverity', ''))})."
            )
            break
    if cve.get("cisaExploitAdd"):
        parts.append(
            f"Listed in CISA Known Exploited Vulnerabilities on {cve['cisaExploitAdd']}: "
            f"{cve.get('cisaVulnerabilityName', '')}. Required action: "
            f"{cve.get('cisaRequiredAction', '')}"
        )
    return cleaner.normalise_whitespace("\n".join(parts))


def load_nvd(
    paths: Iterable[Path], spec: SourceSpec, *, dates: dict[Path, str], max_bytes: int
) -> list[Document]:
    docs = []
    for path in sorted(paths):
        check_size(path, max_bytes)
        payload = json.loads(path.read_text(encoding="utf-8"))
        cve = payload["vulnerabilities"][0]["cve"]
        docs.append(
            Document(
                f"{spec.source_id}/{cve['id']}",
                spec.source_id,
                spec.tier,
                cve["id"],
                f"https://nvd.nist.gov/vuln/detail/{cve['id']}",
                dates[path],
                (Section("Description", nvd_text(cve)),),
            )
        )
    return docs


# --- Corpus -------------------------------------------------------------------------------------


def _verified(lock: dict[str, dict], url: str) -> tuple[Path, str]:
    entry = lock.get(url)
    if not entry:
        raise LoaderError(f"{url} is not in data/sources.lock.json; run download_sources.py")
    path = REPO_ROOT / entry["path"]
    if not path.is_file():
        raise LoaderError(f"{path} is missing; run download_sources.py")
    if sha256_file(path) != entry["sha256"]:
        raise LoaderError(f"{path.name}: SHA-256 differs from data/sources.lock.json")
    return path, entry["retrieved_at"][:10]


def load_corpus(
    specs: dict[str, SourceSpec],
    lock: dict[str, dict],
    *,
    default_max_bytes: int,
    default_max_pages: int,
    drop_sections: Iterable[str] = (),
) -> list[Document]:
    docs: list[Document] = []
    for spec in specs.values():
        cap = spec.max_bytes or default_max_bytes
        if spec.kind == "markdown":
            for url in spec.file_urls():
                path, date = _verified(lock, url)
                docs.append(load_markdown(path, spec, url=url, date=date, max_bytes=cap))
        elif spec.kind == "pdf":
            for url in spec.file_urls():
                path, date = _verified(lock, url)
                docs.append(
                    load_pdf(
                        path,
                        spec,
                        url=url,
                        date=date,
                        max_bytes=cap,
                        max_pages=spec.max_pages or default_max_pages,
                    )
                )
        elif spec.kind == "stix":
            for url in spec.file_urls():
                path, date = _verified(lock, url)
                docs.extend(load_stix(path, spec, date=date, max_bytes=cap))
        elif spec.kind == "cwe":
            index_path, date = _verified(lock, spec.index_url or "")
            for url, entry in lock.items():
                if entry["source_id"] == spec.source_id:
                    _verified(lock, url)
            docs.extend(load_cwe(index_path.parent, spec, date=date, max_bytes=cap))
        elif spec.kind == "nvd":
            dates = {}
            for url, entry in lock.items():
                if entry["source_id"] == spec.source_id:
                    path, date = _verified(lock, url)
                    dates[path] = date
            docs.extend(load_nvd(dates, spec, dates=dates, max_bytes=cap))
        elif spec.kind == "authored":
            folder = REPO_ROOT / (spec.path or "")
            for path in sorted(folder.glob("*.md")):
                docs.append(load_markdown(path, spec, url="", date="", max_bytes=default_max_bytes))
        else:
            raise LoaderError(f"{spec.source_id}: unknown kind {spec.kind!r}")
    dropped = {t.lower() for t in drop_sections}
    return cleaner.dedupe_sections(
        [
            Document(
                d.doc_id,
                d.source_id,
                d.tier,
                d.title,
                d.url,
                d.date,
                tuple(s for s in d.sections if s.title.lower() not in dropped and s.text),
            )
            for d in docs
        ]
    )
