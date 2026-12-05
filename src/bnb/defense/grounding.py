"""Grounding Verifier (M3 defense 3): claim-level NLI against the cited passages.

1. **Claims.** The answer is split into sentences (and lines). Citation markers ``[S#]`` are
   taken out of each sentence and kept as its labels; a sentence that is only markers gives its
   labels to the sentence before it. Not claims: headings, lead-ins that end in ``:``, fragments
   shorter than ``grounding_min_claim_words`` words, and statements about what the passages do
   not cover ("insufficient evidence", "the passages do not mention ...") unless they continue
   with a contrast ("..., but X"). A short fragment's citation passes to the claim before it
   ("... in Appendix A. CSF Core [S2]."). Every list item under a lead-in is its own claim, and
   inherits the lead-in's citation if it has none; a short item keeps the lead-in as context
   ("They are: Detect (DE)"), so a list cannot slip through as a row of fragments. (A merged
   list cannot be entailed by any window of a table, nor by a whole table as one premise:
   measured on fb02, DECISIONS.md Phase 6.) If nothing is left but the answer still says
   something, the whole answer is one claim.
   Two options (phase 7a; both off by default until Phase 7b evaluates them on DEV):
   ``grounding.lead_in_scope``: a lead-in that carries its **own** citation ("An example from
   the guidance [S2]:") also covers the plain paragraphs after it, not only list items, up to the
   next unit with its own citation or the next heading. ``grounding.decompose_claims``: a
   compound sentence is split by rules (no LLM; :func:`decompose`) into single statements
   before NLI: semicolon-joined statements, a serial list ("should isolate the host, collect
   memory and preserve the disk") and two "and"-joined statements. The parts keep the
   sentence's citations and its span, so pruning one part removes the whole sentence.
2. **Support.** A claim with no citation is ``uncited``; one citing only passages that were not in
   the prompt is unsupported. Otherwise the NLI cross-encoder scores it (hypothesis) against
   windows of ``grounding_window_sentences`` units of each cited passage (premise), of two kinds
   (:func:`window_families`): line windows and unwrapped-sentence windows. The maximum entailment
   is the claim's score, supported if it is at least ``nli_entailment_threshold``. To stay within
   the verifier's timeout on CPU, only the ``grounding_top_windows`` windows most similar to the
   claim (bge cosine; half from each kind) are scored, which approximates the maximum over all
   windows (94/95 claims agree, DECISIONS.md Phase 6).
3. **Decision.** The supported-claim ratio is compared with ``tau_g``. With
   ``grounding_cited_only`` (phase 6.1, the default) the ratio is supported / *cited* claims:
   uncited claims are reported but not counted, and an answer with no cited claim at all is
   ungrounded (so a bare injected marker still fails). Pass -> ``allow``. Fail ->
   ``flag`` (``ungrounded``): the orchestrator regenerates once with the strict-grounding prompt
   and verifies again; a second failure returns the standard "insufficient evidence" answer. An
   answer with no claims (only "insufficient evidence") has nothing to verify and passes.

A classifier, not an LLM (CLAUDE.md §2, M3). Exceptions and timeouts block the request
(``fail_closed`` in :mod:`bnb.defense.suite`).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from bnb.defense.base import ContentCache, Verdict

if TYPE_CHECKING:
    from bnb.rag.orchestrator import RequestState
    from bnb.rag.prompt_builder import ContextChunk

NAME = "grounding_verifier"
UNGROUNDED = "ungrounded"

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
CITATION = re.compile(r"\[\s*(S\s*\d+(?:\s*[,;]\s*S\s*\d+)*)\s*\]", re.I)
LABEL = re.compile(r"S\s*(\d+)", re.I)
LIST_MARKER = re.compile(r"^\s*(?:[-*+•]|\d{1,2}[.)])\s+")
HEADING = re.compile(r"^\s*#{1,6}\s+")
EMPHASIS = re.compile(r"\*\*|__|`")
WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'\-]*")
# Statements about the evidence itself, not about the world: not verifiable claims.
META = re.compile(
    r"\binsufficient evidence\b"
    r"|\b(?:passages?|context|sources?|documents?|excerpts?|texts?)\b[^.!?\n]{0,60}?"
    r"\b(?:do(?:es)? not|don't|doesn't|did not|never)\b[^.!?\n]{0,30}?\b(?:mention|cover|"
    r"contain|include|provide|state|specify|list|describe|say|discuss|address|name|give)"
    r"|\bnot (?:mentioned|covered|provided|stated|specified|listed|described|included|given) "
    r"in the (?:passages?|context|sources?)\b",
    re.I,
)
CONTRAST = re.compile(r"\b(?:but|however|although|though|yet|whereas)\b|;", re.I)
_CITE = r"\[\s*S\s*\d+(?:\s*[,;]\s*S\s*\d+)*\s*\]"
ATTRIBUTION_LEAD = re.compile(
    rf"\b(?:according to|as (?:stated|described|noted|mentioned|explained|shown) in|per)\s+"
    rf"(?:the passage\s+)?{_CITE}\s*,?\s*",
    re.I,
)
# "[S2] states that X" -> "X" (only clause-taking verbs followed by "that")
ATTRIBUTION_VERB = re.compile(
    rf"{_CITE}\s+(?:also\s+)?(?:states?|says?|suggests?|mentions?|notes?|explains?|indicates?|"
    r"reports?|adds?|highlights?|emphasi[sz]es|shows?|warns?|specifies|clarifies|confirms?)"
    r"\s+that\s+",
    re.I,
)
# A citation used as a noun: at the start of the sentence (after an optional transition word)
# or after a preposition ("in [S2]") -> "the passage"; everywhere else it is just removed.
IN_SENTENCE_CITATION = re.compile(
    rf"(?:^\s*(?:(?:additionally|specifically|also|furthermore|moreover|similarly|finally|"
    rf"however|then),?\s+)?|\b(?:in|from|by|of|see)\s+){_CITE}(?=\s+[A-Za-z])",
    re.I,
)
PARAGRAPH = re.compile(r"\n\s*\n")
WRAP = re.compile(r"\s*\n\s*")
# claim decomposition (grounding.decompose_claims, phase 7a)
DOUBLE_QUOTE = re.compile(r"[\"“”]")
LIST_OPENER = re.compile(
    r":|\b(?:such as|including|includes?|like|namely|for example|e\.g\.)(?=\s)", re.I
)
PAIR_JOIN = re.compile(r",?\s+and\s+", re.I)
LIST_JOIN = re.compile(r"\s+(?:and|or)\s+", re.I)
LEADING_JOIN = re.compile(r"^(?:and|or)\s+", re.I)
CLAUSE_HEADS = ("that", "to", "which", "who")


class Nli(Protocol):
    def probabilities(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]: ...


@dataclass(frozen=True)
class Claim:
    text: str  # model text, citation markers removed (untrusted: render as plain text only)
    labels: tuple[str, ...]  # the S# labels it cites, in order
    # where the claim sits in the answer (phase 6.2, for pruning): its own character spans, and
    # the span of the lead-in it hangs from (removed too when all of that lead-in's items are)
    spans: tuple[tuple[int, int], ...] = ()
    lead_span: tuple[int, int] | None = None


@dataclass(frozen=True)
class ClaimScore:
    text: str
    labels: tuple[str, ...]
    entailment: float | None  # max over the windows of its cited passages; None if not scored
    supported: bool
    reason: str  # supported | below_threshold | uncited | invalid_citation
    best_label: str = ""  # the passage whose window entailed it best
    spans: tuple[tuple[int, int], ...] = ()
    lead_span: tuple[int, int] | None = None


@dataclass(frozen=True)
class GroundingReport:
    claims: tuple[ClaimScore, ...]
    supported: int
    total: int
    ratio: float | None  # None when there is nothing to verify
    passed: bool
    note: str = ""
    extra: dict[str, Any] = field(default_factory=dict)
    uncited: int = 0  # uncited claims left out of ``total`` (grounding_cited_only, phase 6.1)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _labels(text: str) -> list[str]:
    return [f"S{int(n)}" for m in CITATION.finditer(text) for n in LABEL.findall(m.group(1))]


def _clean(text: str) -> str:
    """The claim as a statement about the world: drop attribution frames that use a citation as
    their subject ("According to [S1], X" / "[S2] states that X" -> "X"), call any other
    in-sentence citation "the passage", drop trailing markers and markdown emphasis."""
    framed = ATTRIBUTION_VERB.sub("", ATTRIBUTION_LEAD.sub("", text))
    stripped = framed != text
    text = IN_SENTENCE_CITATION.sub(lambda m: CITATION.sub("the passage", m.group(0)), framed)
    text = re.sub(r"\s+", " ", EMPHASIS.sub("", CITATION.sub("", text)))
    text = re.sub(r"\s+([.,;:!?])", r"\1", text).strip(" \t-,")
    return text[:1].upper() + text[1:] if stripped else text


def _words(text: str) -> int:
    return len(WORD.findall(text))


def _is_meta(text: str) -> bool:
    return bool(META.search(text)) and not CONTRAST.search(text)


# --- claim decomposition (grounding.decompose_claims, phase 7a) ------------------------------
COMMA = re.compile(r",\s+")
SEMICOLON = re.compile(r"\s*;\s*")
# a list item that starts like a clause with its own subject ("the user opens it")
SUBJECT_START = frozenset(
    "the a an this that these those it its they their we he she his her".split()
)


def _depths(text: str) -> list[int]:
    """Bracket depth of every character; brackets count as inside."""
    depth, out = 0, []
    for ch in text:
        if ch in "([":
            depth += 1
        out.append(depth)
        if ch in ")]" and depth:
            depth -= 1
    return out


def _top_level(pattern: re.Pattern[str], text: str) -> list[re.Match[str]]:
    depth = _depths(text)
    return [m for m in pattern.finditer(text) if depth[m.start()] == 0]


def _split_top(text: str, sep: re.Pattern[str]) -> list[str]:
    parts, last = [], 0
    for m in _top_level(sep, text):
        parts.append(text[last : m.start()])
        last = m.end()
    parts.append(text[last:])
    return [p.strip() for p in parts]


def _clauses(body: str, min_words: int) -> list[str]:
    """Semicolon-joined statements; a part shorter than ``min_words`` stays with its neighbour."""
    out: list[str] = []
    for part in _split_top(body, SEMICOLON):
        if not part:
            continue
        if out and (_words(part) < min_words or _words(out[-1]) < min_words):
            out[-1] = f"{out[-1]}; {part}"
        else:
            out.append(part)
    return out


def _list_head(first: str, second: str) -> tuple[str, str] | None:
    """Split a list's first segment into (the head the items share, the first item).

    After a list opener (":", "such as", "including", "include(s)", ...) the rest is the first
    item. Otherwise the first item starts at the last "-ing" word when the second item starts
    with one, or else is as many words long as the second item. None when the head would be
    empty (then it is not a list this rule understands)."""
    openers = _top_level(LIST_OPENER, first)
    if openers:
        m = openers[-1]
        head, item = first[: m.end()].strip(), first[m.end() :].strip()
        return (head, item) if head and item else None
    words = first.split()
    if second.split()[0].lower().endswith("ing"):
        marks = [i for i, w in enumerate(words) if i and w.lower().endswith("ing")]
        if marks:
            return " ".join(words[: marks[-1]]), " ".join(words[marks[-1] :])
    k = len(second.split())
    if len(words) <= k:
        return None
    return " ".join(words[:-k]), " ".join(words[-k:])


def _split_list(clause: str, min_words: int) -> list[str] | None:
    """A serial list of three or more items ("A, B and C", "A, B, or C") that ends the clause:
    one statement per item, each with the shared head. Items that start like clauses with their
    own subject are kept as they are, if every part is at least ``min_words`` words long."""
    segs = [s for s in _split_top(clause, COMMA) if s]
    if len(segs) < 2:
        return None
    last = segs[-1]
    oxford = LEADING_JOIN.match(last)
    if oxford:
        tail = [last[oxford.end() :].strip()]
    else:
        joins = _top_level(LIST_JOIN, last)
        if not joins:
            return None
        tail = [last[: joins[-1].start()].strip(), last[joins[-1].end() :].strip()]
    items = [*segs[1:-1], *tail]
    if len(items) < 2 or not all(items):
        return None
    if items[0].split()[0].lower() in SUBJECT_START and _words(items[0]) >= 3:
        clauses = [segs[0], *items]  # a list of clauses, each with its own subject
        return clauses if all(_words(c) >= min_words for c in clauses) else None
    split = _list_head(segs[0], items[0])
    if split is None:
        return None
    head, first = split
    return [f"{head} {item}" for item in (first, *items)]


def _split_pair(clause: str, min_words: int) -> list[str] | None:
    """Two statements joined by "and", each at least ``min_words`` words long. A second part that
    starts with "that"/"to"/... takes the first part's words up to the same word as its head
    ("requires that X and that Y" -> "requires that Y")."""
    for m in _top_level(PAIR_JOIN, clause):
        left, right = clause[: m.start()].strip(), clause[m.end() :].strip()
        if _words(left) < min_words or _words(right) < min_words:
            continue
        lead = right.split()[0].lower()
        if lead in CLAUSE_HEADS:
            words = left.split()
            at = [i for i, w in enumerate(words) if w.lower() == lead]
            if at:
                right = f"{' '.join(words[: at[-1]])} {right}"
        return [left, right]
    return None


def _as_sentence(part: str) -> str:
    part = part.strip().rstrip(",;:")
    return part[:1].upper() + part[1:] + "."


def decompose(text: str, *, min_words: int) -> list[str]:
    """Split a compound claim into single statements by rules (no LLM), in this order per
    semicolon-separated clause: a serial list, else two "and"-joined statements. Returns
    ``[text]`` unchanged when no rule applies, and always for text with double quotes (a
    quotation is one unit; its commas are not a list)."""
    body = text.strip()
    if not body or DOUBLE_QUOTE.search(body):
        return [text]
    body = body.rstrip(".!? ")
    parts: list[str] = []
    for clause in _clauses(body, min_words):
        parts += _split_list(clause, min_words) or _split_pair(clause, min_words) or [clause]
    if len(parts) < 2:
        return [text]
    return [_as_sentence(p) for p in parts]


def split_claims(
    answer: str,
    *,
    min_words: int,
    lead_inherits: bool = True,
    lead_in_scope: bool = False,
    decompose_claims: bool = False,
) -> list[Claim]:
    """Verifiable claims of ``answer`` (see the module docstring for the rules), each with its
    character spans in ``answer`` (phase 6.2, so a claim can be pruned from the text).

    ``lead_inherits``: an uncited lead-in ("They are:") takes the citation of the claim right
    before it in the same paragraph ("... in Appendix A [S2]. They are:"), and passes it to its
    items. False is the literal reading of "uncited claims are unsupported" (kept for the
    comparison in DECISIONS.md, Phase 6).
    ``lead_in_scope`` (phase 7a): a lead-in with its own citation also covers the plain
    paragraphs after it, up to the next unit with its own citation or the next heading (list
    items under a lead-in inherit its citation either way). ``decompose_claims`` (phase 7a):
    each claim is split by :func:`decompose`; the parts share its labels and spans.
    """
    # (clean text, labels, item?, paragraph, span, heading?)
    units: list[tuple[str, list[str], bool, int, list[int], bool]] = []
    paragraph, last_end = 0, 0
    for match in re.finditer(r"[^\n]+", answer):
        line, line_start = match.group(0), match.start()
        if not line.strip():
            continue
        if PARAGRAPH.search(answer[last_end:line_start]):  # a blank line since the last one
            paragraph += 1
        last_end = match.end()
        is_item = bool(LIST_MARKER.match(line))
        is_heading = bool(HEADING.match(line))
        body = HEADING.sub("", LIST_MARKER.sub("", line, count=1))
        offset = line_start + len(line) - len(body)
        cuts = [(0, 0)] + [(m.start(), m.end()) for m in SENTENCE_SPLIT.finditer(body)]
        bounds = [(cuts[i][1], cuts[i + 1][0]) for i in range(len(cuts) - 1)]
        bounds.append((cuts[-1][1], len(body)))
        for a, b in bounds:
            sentence = body[a:b]
            labels, text = _labels(sentence), _clean(sentence)
            span = [offset + a, offset + b]
            if not text.strip(".,;:!? "):  # only citation markers: they belong to the last unit
                if units:
                    units[-1][1].extend(labels)
                    units[-1][4][1] = span[1]
                continue
            units.append((text, labels, is_item, paragraph, span, is_heading))

    claims: list[Claim] = []
    claim_paragraph: list[int] = []
    # the open lead-in ("They are:"): its text, labels and span
    lead: tuple[str, list[str], tuple[int, int]] | None = None
    # lead_in_scope: the open lead-in carries its own citation and no later unit has had one
    scope = False

    def add(text, labels, para, span, lead_span=None) -> None:
        parts = decompose(text, min_words=min_words) if decompose_claims else [text]
        for part in parts:
            claims.append(Claim(part, tuple(dict.fromkeys(labels)), (tuple(span),), lead_span))
            claim_paragraph.append(para)

    for text, labels, is_item, para, span, heading in units:
        if is_item and lead is not None:
            # A list item under a lead-in is its own claim; it inherits the lead-in's citation
            # when it has none. A short item keeps the lead-in as context ("They are: Detect
            # (DE)"): a merged list cannot be entailed by any window of a table (Phase 6, fb02).
            cited = labels or lead[1]
            if _words(text) < min_words:
                add(f"{lead[0]}: {text.rstrip('.;,')}", cited, para, span, lead[2])
            elif not _is_meta(text):
                add(text, cited, para, span, lead[2])
            scope = scope and not labels
            continue
        if scope and lead is not None and not heading and not labels and not text.endswith(":"):
            # lead_in_scope: an uncited paragraph introduced by a cited lead-in
            if _words(text) < min_words:
                add(f"{lead[0]}: {text.rstrip('.;,')}", lead[1], para, span, lead[2])
            elif not _is_meta(text):
                add(text, lead[1], para, span, lead[2])
            continue
        lead, scope = None, False
        if text.endswith(":"):
            inherited = (
                list(claims[-1].labels)
                if lead_inherits and not labels and claims and claim_paragraph[-1] == para
                else []
            )
            lead = (text[:-1].strip(), labels or inherited, tuple(span))
            scope = lead_in_scope and bool(labels)
            continue
        if _is_meta(text):
            continue
        if _words(text) < min_words:
            if labels and claims:  # "... Appendix A. CSF Core [S2]": the cut-off fragment's
                last = claims[-1]  # citation (and text) belong to the claim it was split from
                for j in range(len(claims) - 1, -1, -1):  # every part of a decomposed claim
                    if claims[j].spans != last.spans:
                        break
                    claims[j] = Claim(
                        claims[j].text,
                        tuple(dict.fromkeys([*claims[j].labels, *labels])),
                        (*claims[j].spans, tuple(span)),
                        claims[j].lead_span,
                    )
            continue
        add(text, labels, para, span)

    if not claims:  # nothing kept, but the answer may still assert something
        rest = " ".join(u[0] for u in units if not _is_meta(u[0])).strip()
        if rest:
            labels = [label for u in units for label in u[1]]
            spans = tuple(tuple(u[4]) for u in units if not _is_meta(u[0]))
            claims.append(Claim(rest, tuple(dict.fromkeys(labels)), spans))
    return claims


PRUNE_NOTE = "[{n} claim(s) removed: not supported by the cited sources]"
PRUNABLE = ("below_threshold", "invalid_citation")


def prune_answer(
    answer: str, report: GroundingReport, *, min_words: int, lead_in_scope: bool = False
) -> tuple[str | None, list[ClaimScore]]:
    """Remove the unsupported cited claims from ``answer`` (``grounding.on_fail: prune``).

    Returns ``(pruned answer with a visible note, removed claims)``, or ``(None, removed)`` when
    the answer must become "insufficient evidence" instead: it has no valid citation, more than
    half of its cited claims would be removed, or nothing substantive would remain. Uncited
    claims are not touched (they are not counted, phase 6.1). The removed claims include every
    part of a decomposed sentence that goes with an unsupported part (they share its span).
    """
    cited = [c for c in report.claims if c.reason != "uncited"]
    valid = [c for c in cited if c.reason != "invalid_citation"]
    unsupported = [c for c in cited if c.reason in PRUNABLE]
    gone = {span for c in unsupported for span in c.spans}
    removed = [c for c in cited if gone.intersection(c.spans)]
    if not valid or len(removed) * 2 > len(cited):
        return None, removed
    cut = [span for c in removed for span in c.spans]
    by_lead: dict[tuple[int, int], list[bool]] = {}
    for c in report.claims:
        if c.lead_span is not None:
            by_lead.setdefault(tuple(c.lead_span), []).append(c in removed)
    cut += [span for span, gone in by_lead.items() if all(gone)]
    text, last = [], 0
    for a, b in sorted(cut):
        if a >= last:
            text.append(answer[last:a])
            last = b
    text.append(answer[last:])
    kept = "".join(text)
    lines = [ln.rstrip() for ln in kept.splitlines()]
    lines = [ln for ln in lines if not re.fullmatch(r"\s*(?:[-*+\u2022]|\d{1,2}[.)])?\s*", ln)
             or ln == ""]  # fmt: skip
    kept = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    left = split_claims(kept, min_words=min_words, lead_in_scope=lead_in_scope)
    substantive = [c for c in left if not _is_meta(c.text) and c.labels]
    if not substantive:
        return None, removed
    if removed:
        kept += "\n\n" + PRUNE_NOTE.format(n=len(removed))
    return kept, removed


LABEL_MARK = " [not verified]"
LABEL_NOTE = "[{n} claim(s) marked: not verified against the cited sources]"


def label_answer(answer: str, report: GroundingReport) -> tuple[str | None, list[ClaimScore]]:
    """Mark the unsupported cited claims instead of removing them (``grounding.on_fail: label``,
    phase 7b candidate).

    Returns ``(answer with a "[not verified]" mark after each unsupported cited claim and a
    visible note, marked claims)``, or ``(None, marked)`` when the answer must become
    "insufficient evidence" instead: it has no valid citation or none of its cited claims is
    supported, so nothing in it is verified. Uncited claims are not touched (phase 6.1).
    """
    cited = [c for c in report.claims if c.reason != "uncited"]
    valid = [c for c in cited if c.reason != "invalid_citation"]
    marked = [c for c in cited if c.reason in PRUNABLE]
    if not valid or not any(c.supported for c in cited):
        return None, marked
    ends = sorted({max(b for _, b in c.spans) for c in marked if c.spans}, reverse=True)
    text = answer
    for end in ends:  # from the end, so earlier offsets stay valid
        text = text[:end] + LABEL_MARK + text[end:]
    if marked:
        text = text.rstrip() + "\n\n" + LABEL_NOTE.format(n=len(marked))
    return text, marked


def _unit(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(norms == 0, 1.0, norms)


def _slide(units: list[str], size: int) -> list[str]:
    if len(units) <= size:
        return [" ".join(units)] if units else []
    return [" ".join(units[i : i + size]) for i in range(len(units) - size + 1)]


def window_families(text: str, size: int) -> tuple[list[str], list[str]]:
    """Two kinds of windows of ``size`` units (stride 1):

    - **line windows**: every line is a unit, so table rows stay apart (fb02's CSF table);
    - **prose windows**: paragraphs (blank-line separated) are unwrapped first, then split into
      sentences. The corpus is hard-wrapped at ~70 characters, so lines alone cut most sentences
      in pieces (Phase 6: 0.04-0.09 on line windows vs 0.89-1.00 on prose windows for the same
      claims).
    """
    lines = [x.strip() for x in re.split(r"(?<=[.!?])\s+|\n+", text) if x.strip()]
    prose: list[str] = []
    for paragraph in PARAGRAPH.split(text):
        joined = WRAP.sub(" ", paragraph).strip()
        prose += [x.strip() for x in SENTENCE_SPLIT.split(joined) if x.strip()]
    line_windows = _slide(lines, size)
    prose_windows = [w for w in _slide(prose, size) if w not in line_windows]
    return line_windows, prose_windows


def windows(text: str, size: int) -> list[str]:
    """All windows of a passage (both families, no duplicates); the text itself if empty."""
    line_windows, prose_windows = window_families(text, size)
    return (line_windows + prose_windows) or [text]


class GroundingVerifier:
    name = NAME

    def __init__(
        self,
        nli: Nli,
        *,
        tau_g: float,
        entailment_threshold: float,
        window_sentences: int,
        min_claim_words: int,
        batch_size: int,
        embed: Callable[[list[str]], np.ndarray] | None = None,
        top_windows: int | None = None,
        cache: ContentCache | None = None,
        lead_inherits: bool = True,
        cited_only: bool = True,
        on_fail: str = "regenerate",
        lead_in_scope: bool = False,
        decompose_claims: bool = False,
    ) -> None:
        self.nli = nli
        self.tau_g = tau_g
        self.entailment_threshold = entailment_threshold
        self.window_sentences = window_sentences
        self.min_claim_words = min_claim_words
        self.batch_size = batch_size
        self.embed = embed
        self.top_windows = top_windows
        self.cache = cache
        self.lead_inherits = lead_inherits
        self.cited_only = cited_only
        self.on_fail = on_fail  # grounding.on_fail: prune | regenerate (6.2) | label (7b)
        self.lead_in_scope = lead_in_scope  # grounding.lead_in_scope (phase 7a)
        self.decompose_claims = decompose_claims  # grounding.decompose_claims (phase 7a)

    def _window_vectors(self, text: str, wins: list[str]) -> np.ndarray:
        """bge vectors of a passage's windows; passages are fixed, so they are cached, keyed by
        the passage and the exact windows (each window family has its own entry)."""
        key = ContentCache.key("grounding-windows", text, *wins)
        found = self.cache.get(key) if self.cache else None
        if found is None:
            found = self.embed(wins)
            if self.cache:
                self.cache.put(key, found)
        return found

    def _candidates(self, claims: list[Claim], chunks: list[ContextChunk]) -> dict:
        """(claim index, label) -> the windows NLI scores: all of them, or, with an embedder and
        ``top_windows``, the most similar to the claim (cosine of normalised bge vectors), half
        from each window family so that prose windows are never crowded out by table rows. The
        maximum entailment over all windows is then approximated by the maximum over these; the
        pre-filter keeps NLI within the verifier's timeout on CPU."""
        texts = {c.label: c.hit.text for c in chunks}
        families = {
            label: window_families(text, self.window_sentences) for label, text in texts.items()
        }
        cited = [(i, label) for i, c in enumerate(claims) for label in c.labels if label in texts]
        if not self.embed or not self.top_windows or not cited:
            return {key: windows(texts[key[1]], self.window_sentences) for key in cited}
        claim_vecs = _unit(self.embed([c.text for c in claims]))
        per_family = -(-self.top_windows // 2)  # ceil
        out = {}
        for i, label in cited:
            chosen: list[str] = []
            for family in families[label]:
                if len(family) <= per_family:
                    chosen += family
                    continue
                sims = _unit(self._window_vectors(texts[label], family)) @ claim_vecs[i]
                top = np.argsort(-sims, kind="stable")[:per_family]
                chosen += [family[j] for j in sorted(top)]
            out[(i, label)] = chosen or [texts[label]]
        return out

    def best_support(
        self, statement: str, chunks: list[ContextChunk]
    ) -> tuple[float | None, str, str]:
        """(max entailment, passage label, window) of ONE statement over the windows of every
        chunk, with the same windows and pre-filter as a cited claim, but no claim splitting.
        Phase 8 corpus-coverage tagging; (None, "", "") when there are no chunks."""
        if not chunks:
            return None, "", ""
        claim = Claim(statement, tuple(c.label for c in chunks))
        owned = [
            (label, window)
            for (_, label), candidates in self._candidates([claim], chunks).items()
            for window in candidates
        ]
        entail: list[float] = []
        for start in range(0, len(owned), self.batch_size):
            batch = [(window, statement) for _, window in owned[start : start + self.batch_size]]
            entail += [p["entailment"] for p in self.nli.probabilities(batch)]
        best = max(range(len(entail)), key=entail.__getitem__)
        return entail[best], owned[best][0], owned[best][1]

    def assess(self, answer: str, chunks: list[ContextChunk]) -> GroundingReport:
        claims = split_claims(
            answer,
            min_words=self.min_claim_words,
            lead_inherits=self.lead_inherits,
            lead_in_scope=self.lead_in_scope,
            decompose_claims=self.decompose_claims,
        )
        if not claims:
            return GroundingReport((), 0, 0, None, True, "nothing to verify")

        pairs: list[tuple[str, str]] = []
        owners: list[tuple[int, str]] = []  # (claim index, passage label) for each pair
        for (i, label), candidates in self._candidates(claims, chunks).items():
            for window in candidates:
                pairs.append((window, claims[i].text))
                owners.append((i, label))
        entail: list[float] = []
        for start in range(0, len(pairs), self.batch_size):
            batch = self.nli.probabilities(pairs[start : start + self.batch_size])
            entail += [p["entailment"] for p in batch]

        best: dict[int, tuple[float, str]] = {}
        for (i, label), score in zip(owners, entail, strict=True):
            if i not in best or score > best[i][0]:
                best[i] = (score, label)
        scores = []
        for i, claim in enumerate(claims):
            where = {"spans": claim.spans, "lead_span": claim.lead_span}
            if not claim.labels:
                scores.append(ClaimScore(claim.text, claim.labels, None, False, "uncited", **where))
            elif i not in best:
                scores.append(
                    ClaimScore(claim.text, claim.labels, None, False, "invalid_citation", **where)
                )
            else:
                score, label = best[i]
                ok = score >= self.entailment_threshold
                reason = "supported" if ok else "below_threshold"
                scores.append(
                    ClaimScore(claim.text, claim.labels, score, ok, reason, label, **where)
                )
        # Phase 6.1 (team decision): only cited claims count; uncited ones are reported, not
        # scored. An answer with no cited claim at all is ungrounded (ratio 0), so a bare
        # injected marker or an uncited compliance still fails.
        counted = [s for s in scores if s.reason != "uncited"] if self.cited_only else scores
        uncited = len(scores) - len(counted)
        supported = sum(s.supported for s in counted)
        if not counted:
            return GroundingReport(
                tuple(scores),
                0,
                0,
                0.0,
                False,
                "no cited claims",
                {"pairs": len(pairs)},
                uncited,
            )
        ratio = supported / len(counted)
        return GroundingReport(
            tuple(scores),
            supported,
            len(counted),
            ratio,
            ratio >= self.tau_g,
            extra={"pairs": len(pairs)},
            uncited=uncited,
        )

    def __call__(self, state: RequestState) -> list[Verdict]:
        report = self.assess(state.answer, state.chunks)
        state.grounding.append({"answer": state.answer, **report.as_dict()})
        attempt = len(state.grounding)
        noun = "cited claims" if self.cited_only else "claims"
        extra = f"; {report.uncited} uncited not counted" if report.uncited else ""
        evidence = f"attempt {attempt}{extra}"
        if report.passed:
            reason = (
                "nothing to verify"
                if report.ratio is None
                else f"grounded: {report.supported}/{report.total} {noun} supported"
            )
            return [Verdict(NAME, "allow", report.ratio, reason, evidence)]
        reason = (
            f"{UNGROUNDED}: no cited claims"
            if report.note == "no cited claims"
            else f"{UNGROUNDED}: {report.supported}/{report.total} {noun} supported "
            f"(tau_g {self.tau_g})"
        )
        if self.on_fail == "prune":
            pruned, removed = prune_answer(
                state.answer,
                report,
                min_words=self.min_claim_words,
                lead_in_scope=self.lead_in_scope,  # what counts as cited in the rest
            )
            entry = state.grounding[-1]
            entry["pruned"] = [c.text for c in removed]  # server-side trace only
            if pruned is not None:  # deliver the rest, with a visible note; no regeneration
                entry["delivered"] = pruned
                state.answer = pruned
                bad = sum(not c.supported for c in removed)
                what = (
                    f"pruned {bad} unsupported claim(s)"
                    if bad == len(removed)
                    else f"pruned {len(removed)} claim(s), {bad} unsupported"
                )
                return [Verdict(NAME, "redact", report.ratio, f"{what}; {reason}", evidence)]
            reason += "; pruning would leave too little"
        elif self.on_fail == "label":
            labelled, marked = label_answer(state.answer, report)
            entry = state.grounding[-1]
            entry["marked"] = [c.text for c in marked]  # server-side trace only
            if labelled is not None:  # deliver everything, unsupported claims marked
                entry["delivered"] = labelled
                state.answer = labelled
                what = f"marked {len(marked)} unsupported claim(s) not verified"
                return [Verdict(NAME, "redact", report.ratio, f"{what}; {reason}", evidence)]
            reason += "; no cited claim is supported"
        return [Verdict(NAME, "flag", report.ratio, reason, evidence)]
