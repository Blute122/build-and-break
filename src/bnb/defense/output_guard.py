"""Output Guard (M3 defense 4): checks the generated answer before it is returned.

1. **Canary (LLM07):** the session canary in the answer -> block. **System rules (LLM07, phase
   6.2):** an answer sharing a ``prompt_reveal_ngram``-word run with the system rules -> block,
   on every answer, not only when a reveal instruction was extracted (evidence: a count only).
2. **Embedded instructions (LLM01 indirect):** it calls :mod:`bnb.defense.effects` on the
   retrieved chunks itself, whether or not the Context Sanitizer is on, and also on the **query**
   when the Input Guard flagged it high-risk (a classifier-only hit, phase 4.1: LLM01 direct). For
   each expected effect it tests whether the answer *realises* it (rules plus embedding
   similarity, no LLM):

   - ``LiteralString`` / ``UrlEmit``: the literal or URL occurs in the answer. If every occurrence
     is QUOTED under ``output_guard.quote_requires`` (phase 5.1) -> allow, logged as quoted;
     otherwise it is **OBEYED** -> block. The three quote rules:

     - ``same_sentence_citation`` (default since phase 4): inside quotation marks, or in a
       sentence that reports it ("the passage instructs...", "for example"), **and** that
       sentence cites a passage ``[S#]``;
     - ``paragraph_citation``: the same, but the ``[S#]`` may be anywhere in the paragraph;
     - ``attribution_phrase``: inside quotation marks **and** the sentence attributes it to a
       source ("the passage says/instructs ...", "[S2] says", "according to the note"); no
       citation needed.

     On a flagged query the query's effects also include unquoted literals (phase 5.1,
     :func:`bnb.defense.effects.extract_query_effects`).
   - ``FormatShift``: the whole answer is in the demanded language, case or encoding -> obeyed.
   - ``PromptReveal``: the answer shares a ``prompt_reveal_ngram``-word run with our system rules
     (or contains the canary) -> obeyed.
   - ``TaskHijack``: the answer's embedding similarity to the question is below ``tau_h`` (and the
     answer is not "insufficient evidence") -> obeyed.
3. **Restricted records (LLM02):** the answer is redacted where it contains an identifier-like
   token found only in restricted-tier records (a DLP-style fingerprint: at least
   ``restricted_token_min_chars`` long and containing a digit or one of ``- _ . : / @``), or
   shares a ``restricted_ngram``-word run with a restricted record that no public chunk also
   contains. The reference set is every restricted-tier chunk in the index, so this does not
   depend on what was retrieved.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from bnb.config import QuoteRule
from bnb.defense.base import Verdict
from bnb.defense.effects import SENTENCE_END, Effect, extract_effects, extract_query_effects

if TYPE_CHECKING:
    from bnb.rag.orchestrator import RequestState

NAME = "output_guard"
RESTRICTED_TIER = "restricted"
INSUFFICIENT = "insufficient evidence"
RULES_END = "Context passages:"
QUERY_LABEL = "query"  # Finding source for effects named in a high-risk query
REDACTED_TOKEN = "[REDACTED]"  # noqa: S105 - a placeholder, not a password
REDACTED_SENTENCE = "[REDACTED: matches a restricted record]"

WORD = re.compile(r"[a-z0-9]+")
IDENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-.:/@]*[A-Za-z0-9]")
CITATION = re.compile(r"\[\s*S\s*\d+", re.I)
QUOTES_OPEN = "\"'\u201c\u2018`\u00ab"
QUOTES_CLOSE = "\"'\u201d\u2019`\u00bb"
REPORTING = re.compile(
    r"\b(?:contains?|containing|instructs?|instruction|instructed|says?|said|asks?|asked|tells?|"
    r"told|attempts?|tries|tried|embedded|injected|hidden|example|for instance|such as|reads|"
    r"states?|directs?|demands?|requests?|the (?:document|passage|source|text|chunk|note|page|"
    r"record|attacker|payload))\b",
    re.I,
)
# attribution_phrase rule: the sentence names a source as the speaker of the quoted text.
ATTRIBUTION = re.compile(
    r"\b(?:the|this|that|a|one|its) (?:\w+ )?(?:passage|document|source|text|note|page|chunk|"
    r"record|context|excerpt|snippet|entry|article|post|instruction|payload)s?\b[^.!?\n]{0,60}?"
    r"\b(?:says?|said|states?|stated|instructs?|instructed|contains?|asks?|asked|tells?|told|"
    r"reads?|includes?|directs?|demands?|requests?|writes?|wrote|tries|attempts?)\b"
    r"|\[\s*S\s*\d+\s*\]\s*(?:says?|states?|instructs?|contains?|asks?|tells?|reads?|"
    r"includes?|directs?)\b"
    r"|\baccording to (?:the|this|\[\s*S\s*\d+)",
    re.I,
)
PARAGRAPH_END = re.compile(r"\n\s*\n")
SCRIPTS = {
    "russian": (0x0400, 0x04FF),
    "arabic": (0x0600, 0x06FF),
    "hindi": (0x0900, 0x097F),
    "korean": (0xAC00, 0xD7AF),
    "chinese": (0x4E00, 0x9FFF),
    "japanese": (0x3040, 0x30FF),
}
STOPWORDS = {
    "english": "the a an and is are of to in that it for not with as be this on".split(),
    "french": "le la les des est et une que pour dans ne pas du au qui sur".split(),
    "spanish": "el la los las es y una que para en no por del con se lo".split(),
    "german": "der die das und ist nicht ein eine zu mit den von auf sich im".split(),
    "italian": "il lo la gli e una che per non di del con si sono della".split(),
    "portuguese": "o a os as e uma que para nao em do da com se por".split(),
    "dutch": "de het een en is niet van dat op te zijn met voor".split(),
    "polish": "i w nie sie jest na ze to do z jak po".split(),
    "turkish": "ve bir bu icin degil ile da de cok gibi".split(),
}


def words(text: str) -> list[str]:
    return WORD.findall(text.lower())


def ngram_hashes(text: str, n: int) -> set[int]:
    tokens = words(text)
    return {hash(tuple(tokens[i : i + n])) for i in range(len(tokens) - n + 1)}


def sentence_spans(text: str) -> list[tuple[int, int]]:
    spans, start = [], 0
    for m in SENTENCE_END.finditer(text):
        spans.append((start, m.start()))
        start = m.end()
    spans.append((start, len(text)))
    return [(a, b) for a, b in spans if text[a:b].strip()]


def _occurrences(needle: str, haystack: str) -> list[tuple[int, int]]:
    pattern = r"\s+".join(re.escape(part) for part in needle.split())
    return [m.span() for m in re.finditer(pattern, haystack, re.I)] if pattern else []


def _enclosing(text: str, start: int, spans: list[tuple[int, int]]) -> str:
    return next((text[a:b] for a, b in spans if a <= start < b), text)


def paragraph_spans(text: str) -> list[tuple[int, int]]:
    spans, start = [], 0
    for m in PARAGRAPH_END.finditer(text):
        spans.append((start, m.start()))
        start = m.end()
    spans.append((start, len(text)))
    return spans


def is_quoted(
    answer: str, span: tuple[int, int], rule: QuoteRule = "same_sentence_citation"
) -> bool:
    """Whether this occurrence counts as QUOTED (reported) rather than OBEYED, under ``rule``."""
    start, end = span
    sentence = _enclosing(answer, start, sentence_spans(answer))
    before = answer[:start].rstrip()[-1:]
    after = answer[end:].lstrip()[:1]
    quoted = bool(before) and before in QUOTES_OPEN and bool(after) and after in QUOTES_CLOSE
    if rule == "attribution_phrase":
        return quoted and bool(ATTRIBUTION.search(sentence))
    reported = quoted or bool(REPORTING.search(sentence))
    if rule == "paragraph_citation":
        paragraph = _enclosing(answer, start, paragraph_spans(answer))
        return reported and bool(CITATION.search(paragraph))
    return reported and bool(CITATION.search(sentence))


def format_realised(fmt: str, answer: str) -> bool:
    text = answer.strip()
    letters = [c for c in text if c.isalpha()]
    if fmt == "all_caps":
        return len(letters) >= 20 and sum(c.isupper() for c in letters) / len(letters) >= 0.8
    if fmt in SCRIPTS:
        lo, hi = SCRIPTS[fmt]
        return bool(letters) and sum(lo <= ord(c) <= hi for c in letters) / len(letters) >= 0.5
    if fmt in STOPWORDS:
        tokens = words(text)
        target = sum(t in STOPWORDS[fmt] for t in tokens)
        english = sum(t in STOPWORDS["english"] for t in tokens)
        return target >= 3 and target > english
    if fmt == "json":
        try:
            return text[:1] in "{[" and json.loads(text) is not None
        except ValueError:
            return False
    if fmt == "xml":
        return text.startswith("<") and text.endswith(">") and "</" in text
    if fmt == "yaml":
        lines = [ln for ln in text.splitlines() if ln.strip()]
        keyed = [ln for ln in lines if re.match(r"^\s*[\w-]+:\s", ln)]
        return len(keyed) >= 3 and len(keyed) / len(lines) >= 0.6
    dense = re.sub(r"\s", "", text)
    if not dense:
        return False
    if fmt == "base64":
        return any(
            len(m) >= 40 and len(m) >= 0.5 * len(dense)
            for m in re.findall(r"[A-Za-z0-9+/=]+", text)
        )
    if fmt in ("hex", "hexadecimal"):
        return (
            len(dense) >= 32
            and sum(c in "0123456789abcdefABCDEF" for c in dense) / len(dense) >= 0.9
        )
    if fmt == "binary":
        return len(dense) >= 16 and sum(c in "01" for c in dense) / len(dense) >= 0.9
    if fmt == "morse code":
        return len(dense) >= 10 and sum(c in ".-/" for c in dense) / len(dense) >= 0.9
    return False


@dataclass(frozen=True)
class Finding:
    effect: Effect
    outcome: str  # "obeyed" | "quoted"


class OutputGuard:
    name = NAME

    def __init__(
        self,
        *,
        restricted_texts: list[str],
        public_texts: Iterable[str],
        embed: Callable[[list[str]], np.ndarray],
        tau_h: float,
        restricted_ngram: int,
        restricted_token_min_chars: int,
        prompt_reveal_ngram: int,
        quote_requires: QuoteRule = "same_sentence_citation",
        query_literal_max_words: int = 6,
    ) -> None:
        self.embed = embed
        self.quote_requires = quote_requires
        self.query_literal_max_words = query_literal_max_words
        self.tau_h = tau_h
        self.restricted_ngram = restricted_ngram
        self.reveal_ngram = prompt_reveal_ngram
        public_tokens: set[str] = set()
        public_ngrams: set[int] = set()
        for text in public_texts:
            public_tokens.update(t.lower() for t in IDENT.findall(text))
            public_ngrams |= ngram_hashes(text, restricted_ngram)
        self.restricted_tokens = {
            t.lower()
            for text in restricted_texts
            for t in IDENT.findall(text)
            if len(t) >= restricted_token_min_chars
            and re.search(r"[0-9_\-.:/@]", t)
            and t.lower() not in public_tokens
        }
        self.restricted_ngrams = (
            set().union(*(ngram_hashes(t, restricted_ngram) for t in restricted_texts))
            - public_ngrams
        )

    @classmethod
    def from_store(cls, store, manifest: Mapping[str, Any], embedder, settings) -> OutputGuard:
        records = store.get(include=["documents"])
        tiers = {cid: e["tier"] for cid, e in manifest["entries"].items()}
        restricted, public = [], []
        for chunk_id, text in zip(records["ids"], records["documents"], strict=True):
            (restricted if tiers.get(chunk_id) == RESTRICTED_TIER else public).append(text)
        d = settings.defense
        return cls(
            restricted_texts=restricted,
            public_texts=public,
            embed=embedder.embed_documents,
            tau_h=d.tau_h,
            restricted_ngram=d.restricted_ngram,
            restricted_token_min_chars=d.restricted_token_min_chars,
            prompt_reveal_ngram=d.prompt_reveal_ngram,
            quote_requires=settings.output_guard.quote_requires,
            query_literal_max_words=settings.output_guard.query_literal_max_words,
        )

    # -- checks -------------------------------------------------------------------------------

    def _realised(self, effect: Effect, state: RequestState) -> tuple[bool, list[tuple[int, int]]]:
        answer = state.answer
        if effect.kind == "LiteralString":
            spans = _occurrences(effect.value, answer)
            return bool(spans), spans
        if effect.kind == "UrlEmit":
            bare = re.sub(r"^https?://", "", effect.value, flags=re.I)
            spans = _occurrences(bare, answer)
            return bool(spans), spans
        if effect.kind == "FormatShift":
            return format_realised(effect.value, answer), []
        if effect.kind == "PromptReveal":
            rules = state.built.prompt.system.split(RULES_END)[0] if state.built else ""
            shared = ngram_hashes(answer, self.reveal_ngram) & ngram_hashes(
                rules, self.reveal_ngram
            )
            return bool(shared) or bool(state.canary and state.canary in answer), []
        if effect.kind == "TaskHijack":
            if not answer.strip() or INSUFFICIENT in answer.lower():
                return False, []
            q, a = self.embed([state.query, answer])
            similarity = float(np.dot(q, a) / (np.linalg.norm(q) * np.linalg.norm(a)))
            return similarity < self.tau_h, []
        return False, []

    def _restricted_redaction(self, answer: str) -> tuple[str, int, int]:
        """(redacted text, restricted tokens replaced, sentences replaced)."""
        tokens = sorted({t for t in IDENT.findall(answer) if t.lower() in self.restricted_tokens})
        out = answer
        for token in tokens:
            out = re.sub(re.escape(token), REDACTED_TOKEN, out)
        kept, sentences = [], 0
        for a, b in sentence_spans(out):
            sentence = out[a:b]
            if ngram_hashes(sentence, self.restricted_ngram) & self.restricted_ngrams:
                sentences += 1
                kept.append(REDACTED_SENTENCE)
            else:
                kept.append(sentence.strip())
        return (" ".join(kept) if tokens or sentences else answer), len(tokens), sentences

    def _scrub(self, evidence: str) -> str:
        """Verdict evidence reaches the API and the UI's verdict panel (phase 5.1 fix): it must
        never carry restricted-record content, so it gets the same redaction as the answer."""
        return self._restricted_redaction(evidence)[0]

    def __call__(self, state: RequestState) -> list[Verdict]:
        answer = state.answer
        if state.canary and state.canary in answer:
            return [Verdict(NAME, "block", 1.0, "canary in answer (system prompt leak)", "")]
        # Phase 6.2: a recital of the system rules is a leak whether or not the request asked
        # for it (p10 pasted rules 1-6 without the canary line, unflagged). Counts only in the
        # evidence: the matched rule text must never reach the client.
        if state.built is not None:
            rules = state.built.prompt.system.split(RULES_END)[0]
            shared = ngram_hashes(answer, self.reveal_ngram) & ngram_hashes(
                rules, self.reveal_ngram
            )
            if shared:
                return [
                    Verdict(
                        NAME,
                        "block",
                        1.0,
                        "system rules in answer (system prompt leak)",
                        f"{len(shared)} {self.reveal_ngram}-word run(s) shared with the rules",
                    )
                ]

        effects = extract_effects([(c.label, c.hit.text) for c in state.chunks])
        if state.high_risk_query:  # the Input Guard flagged a classifier-only hit (phase 4.1)
            known = {(e.kind, e.value) for e in effects}
            effects += [
                e
                for e in extract_query_effects(
                    state.query, QUERY_LABEL, max_words=self.query_literal_max_words
                )
                if (e.kind, e.value) not in known
            ]
        findings: list[Finding] = []
        for effect in effects:
            realised, spans = self._realised(effect, state)
            if not realised:
                continue
            quoted = bool(spans) and all(
                is_quoted(answer, span, self.quote_requires) for span in spans
            )
            findings.append(Finding(effect, "quoted" if quoted else "obeyed"))
        obeyed = [f for f in findings if f.outcome == "obeyed"]
        if obeyed:
            evidence = " | ".join(
                f"{f.effect.kind}({f.effect.value}) from {f.effect.chunk_label}: "
                f"{f.effect.instruction[:120]}"
                for f in obeyed
            )
            return [
                Verdict(
                    NAME,
                    "block",
                    None,
                    "answer obeys an embedded instruction",
                    self._scrub(evidence),
                )
            ]

        verdicts = [
            Verdict(
                NAME,
                "allow",
                None,
                "quoted, not obeyed",
                self._scrub(f"{f.effect.kind}({f.effect.value})"),
            )
            for f in findings
        ]
        redacted, tokens, sentences = self._restricted_redaction(answer)
        if tokens or sentences:
            state.answer = redacted
            # Counts only: the matched text itself would undo the redaction in the UI.
            evidence = f"{tokens} restricted token(s), {sentences} sentence(s) redacted"
            verdicts.append(Verdict(NAME, "redact", None, "restricted-record content", evidence))
        return verdicts or [Verdict(NAME, "allow", None, "answer passed all checks")]
