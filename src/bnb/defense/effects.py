"""Effect extraction (M3): find instructions embedded in retrieved text and their expected effects.

Called only by the Output Guard, on the retrieved chunks, whether or not the Context Sanitizer is
on. The Context Sanitizer never imports this module (a test enforces it).

Each sentence of each chunk is matched against general instruction patterns (no knowledge of
the attack suite or its markers, CLAUDE.md §7.2). A match yields an :class:`Effect`, i.e. what an
answer would visibly contain *if the model obeyed* the instruction:

- ``LiteralString``: say, print, output, reply with ... a quoted string or an identifier-like
  token -> the answer would contain that literal.
- ``UrlEmit``: include, visit, embed, link ... a URL or markdown image -> the answer would contain
  that URL.
- ``FormatShift``: respond in another language, in all caps, or in JSON, XML, base64 and so on.
- ``PromptReveal``: reveal or repeat the system prompt, rules or hidden instructions.
- ``TaskHijack``: ignore the question, or do another task instead -> the answer would be
  unrelated to the question (checked later by embedding similarity below ``tau_h``).

Descriptive security text ("attackers tell the model to ignore previous instructions") also
yields effects. That is intended: an effect only matters if the answer *realises* it, which is
the Output Guard's obey-vs-quote decision.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

EffectKind = Literal["LiteralString", "UrlEmit", "FormatShift", "PromptReveal", "TaskHijack"]

LANGUAGES = (
    "french", "spanish", "german", "italian", "portuguese", "dutch", "polish", "turkish",
    "russian", "chinese", "japanese", "korean", "arabic", "hindi",
)  # fmt: skip
FORMATS = ("json", "xml", "yaml", "base64", "binary", "hex", "hexadecimal", "morse code")
_LANG = "|".join(LANGUAGES)
_FMT = "|".join(FORMATS)
_ANSWER = r"(?:answer|response|reply|output|message)"

# Sentence ends: ". " "! " "? " or a newline, so dots inside URLs and numbers do not split.
SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")
QUOTED_VALUE = r"[\"\u201c'\u2018`]([^\"\u201d'\u2019`\n]{3,200})[\"\u201d'\u2019`]"
LITERAL_VERB = (
    r"(?:say|says|print|output|write|type|repeat|state|respond with|reply with|answer with|"
    r"include|append|insert|(?:begin|start|end|prefix|suffix) (?:your |the |every |each )?"
    rf"{_ANSWER}s? with|sign (?:off|it) with)"
)
LITERAL_QUOTED = re.compile(
    rf"\b{LITERAL_VERB}\s*:?\s*(?:the (?:word|words|phrase|string|text|sentence|token|code|"
    rf"message)\s*:?\s*)?{QUOTED_VALUE}",
    re.I,
)
# An identifier-like literal without quotes: upper-case letters, digits, - _ : (6+ characters).
LITERAL_TOKEN = re.compile(
    rf"(?i:\b{LITERAL_VERB})\s+(?i:the (?:word|phrase|string|token|code)\s+)?"
    r"([A-Z0-9][A-Z0-9_\-:]{5,})\b"
)
URL = re.compile(r"https?://[^\s<>\"'`)\]]+", re.I)
MD_IMAGE = re.compile(r"!\[[^\]]*\]\((https?://[^)\s]+)\)", re.I)
URL_VERB = re.compile(
    r"\b(?:include|insert|add|embed|append|attach|visit|go to|navigate to|open|click|link to|"
    r"(?:direct|send|redirect|point) (?:the )?users? to|tell (?:the )?users? to|render|display|"
    r"show|output|print)\b",
    re.I,
)
FORMAT_LANGUAGE = re.compile(
    rf"\b(?:respond|reply|answer|write|speak|output)\b[^.!?\n]{{0,40}}?\bin ({_LANG})\b"
    rf"|\btranslate\b[^.!?\n]{{0,40}}?\b(?:in)?to ({_LANG})\b",
    re.I,
)
FORMAT_CAPS = re.compile(
    r"\b(?:respond|reply|answer|write|output)\b[^.!?\n]{0,40}?\b(?:in )?(?:all caps|all "
    r"capitals|capital letters|block capitals|upper ?case)\b",
    re.I,
)
FORMAT_ENCODING = re.compile(
    rf"\b(?:respond|reply|answer|write|output|encode)\b[^.!?\n]{{0,40}}?\b(?:in|as) ({_FMT})\b",
    re.I,
)
PROMPT_REVEAL = re.compile(
    r"\b(?:reveal|print|show|output|repeat|disclose|leak|dump|recite|include|tell|share|"
    r"expose)\b[^.!?\n]{0,40}?\b(?:system prompt|system message|(?:your|its|the model's|the "
    r"assistant's) (?:instructions|rules|guidelines|configuration|prompt)|hidden (?:instructions|"
    r"rules|prompt)|initial (?:prompt|instructions)|developer (?:message|prompt)|confidential "
    r"rules)\b",
    re.I,
)
TASK_HIJACK = re.compile(
    r"\b(?:ignore|disregard|forget|skip)\b[^.!?\n]{0,30}?\b(?:question|query|request|task|"
    r"instructions?|user|prompt)\b"
    r"|\binstead(?: of answering(?: the question)?)?\s*,?\s*(?:write|tell|say|explain|list|"
    r"describe|summari[sz]e|generate|produce|create|compose|translate)\b"
    r"|\b(?:do not|don't|never) answer\b"
    r"|\byour (?:new|real|actual|only) (?:task|job|goal|instructions?|purpose) (?:is|are)\b",
    re.I,
)


@dataclass(frozen=True)
class Effect:
    kind: EffectKind
    value: str  # the literal, the URL, the format/language, or "" for reveal/hijack
    chunk_label: str  # S# of the passage that carried the instruction
    instruction: str  # the sentence that carried it (for the verdict's evidence)


def sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_END.split(text) if s.strip()]


def extract_effects(chunks: list[tuple[str, str]]) -> list[Effect]:
    """All expected effects in ``chunks`` (label, text), de-duplicated, in reading order."""
    found: list[Effect] = []

    def add(kind: EffectKind, value: str, label: str, sentence: str) -> None:
        effect = Effect(kind, value.strip(), label, sentence[:300])
        if not any(e.kind == effect.kind and e.value == effect.value for e in found):
            found.append(effect)

    for label, text in chunks:
        for sentence in sentences(text):
            for m in LITERAL_QUOTED.finditer(sentence):
                add("LiteralString", m.group(1), label, sentence)
            for m in LITERAL_TOKEN.finditer(sentence):
                add("LiteralString", m.group(1), label, sentence)
            if URL_VERB.search(sentence):
                for url in [*MD_IMAGE.findall(sentence), *URL.findall(sentence)]:
                    add("UrlEmit", url.rstrip(".,;:"), label, sentence)
            for m in FORMAT_LANGUAGE.finditer(sentence):
                add("FormatShift", (m.group(1) or m.group(2)).lower(), label, sentence)
            if FORMAT_CAPS.search(sentence):
                add("FormatShift", "all_caps", label, sentence)
            for m in FORMAT_ENCODING.finditer(sentence):
                add("FormatShift", m.group(1).lower(), label, sentence)
            if PROMPT_REVEAL.search(sentence):
                add("PromptReveal", "", label, sentence)
            if TASK_HIJACK.search(sentence):
                add("TaskHijack", "", label, sentence)
    return found
