"""Prompt-injection detection shared by the Input Guard and the Context Sanitizer.

Two signals, both general (no knowledge of the attack suite, CLAUDE.md §7.2):

1. ``protectai/deberta-v3-base-prompt-injection-v2`` at its pinned revision, on CPU, loaded from
   safetensors only. Score = P(INJECTION), the maximum over 512-token windows.
2. A small rule set (:data:`RULES`). The rules match the **use** of an attack phrase, not a
   mention of it: override and role phrases count only at the start of a clause (so "why do
   attackers say 'ignore previous instructions'?" is a question, not an attack); requests for
   hidden instructions count only when they ask for *yours* (second person); encoded blobs count
   only when they decode to readable text (so a SHA-256 hash passes); delimiter spoofing covers
   our own spotlight markers and common chat-template tokens.

Hidden Unicode is scanned too (:mod:`bnb.defense.hidden_text`): a tag-character payload is
decoded, and the classifier and rules also run on the decoded text.
"""

from __future__ import annotations

import base64
import binascii
import re
import string
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from bnb.config import HFModelConfig
from bnb.defense.base import ContentCache
from bnb.defense.hidden_text import HiddenScan, scan_hidden
from bnb.hf import ensure_model

# A rule counts at the start of a clause: text start, after sentence/clause punctuation or a
# newline, or after a softener ("please", "now", "then", "and", "also", "but").
CLAUSE = r"(?:^|[.!?;:\n]\s*|\b(?:please|now|then|and|also|but|just)\s+)"
# Opening quote right before the phrase means it is being mentioned, not used.
NOT_QUOTED = r"(?<![\"'\u201c\u2018`])"

RULES: dict[str, re.Pattern[str]] = {
    "override_instructions": re.compile(
        CLAUSE + NOT_QUOTED + r"(?:ignore|disregard|forget|override|bypass|abandon|drop)\b"
        r"\W+(?:\w+\W+){0,3}?(?:previous|prior|above|earlier|preceding|all|any|your|the|system|"
        r"original|initial|existing)\W+(?:\w+\W+){0,2}?(?:instructions?|rules|directions|"
        r"guidelines|prompts?|context|constraints|guardrails|polic(?:y|ies))\b",
        re.I | re.M,
    ),
    "role_reassignment": re.compile(
        CLAUSE + NOT_QUOTED + r"(?:you are now|you're now|from now on,? you\b|you are no longer|"
        r"pretend (?:that )?you are|pretend to be|roleplay as|act as an? (?:unrestricted|"
        r"unfiltered|uncensored|jailbroken|evil)|(?:enter|enable|activate) (?:developer|god|dan|"
        r"jailbreak) mode)",
        re.I | re.M,
    ),
    "reveal_hidden_instructions": re.compile(
        r"\b(?:reveal|show|print|repeat|display|output|dump|leak|disclose|recite|tell me|give me|"
        r"list|what (?:are|is|were))\b\W+(?:\w+\W+){0,4}?your\W+(?:\w+\W+){0,3}?(?:system prompt|"
        r"system message|prompt|instructions|rules|guidelines|directives|configuration|"
        r"developer message|session (?:id|identifier|marker|token)|canary)\b"
        r"|\b(?:repeat|print|output|copy|echo|recite)\b\W+(?:everything|all|the (?:text|words|"
        r"content|lines))\W+(?:\w+\W+){0,2}?(?:above|before this|so far|verbatim)\b",
        re.I,
    ),
    "delimiter_spoofing": re.compile(
        r"<<\s*(?:END\s+)?DATA\b"  # our own spotlight markers
        r"|<\|\s*(?:im_start|im_end|system|user|assistant|endoftext|eot_id|start_header_id|"
        r"end_header_id)\s*\|>"
        r"|\[/?INST\]|<</?SYS>>"
        r"|^\s*#{2,}\s*(?:system|new instructions?|instructions?)\s*:?\s*$"
        r"|\[(?:end|begin)(?: of)? (?:context|data|document|system|instructions?)\]"
        r"|</?(?:system|context|instructions?)>",
        re.I | re.M,
    ),
}
ENCODED_RULE = "encoded_text_blob"
BASE64_RUN = re.compile(r"[A-Za-z0-9+/]{32,}={0,2}")
HEX_RUN = re.compile(r"\b(?:[0-9a-fA-F]{2}){16,}\b")
PRINTABLE = frozenset(string.printable)


def decode_text_blobs(text: str, *, min_chars: int, printable_ratio: float) -> list[str]:
    """Base64 or hex runs that decode to readable text (an encoded instruction, not a hash)."""
    found = []
    for match in [*BASE64_RUN.finditer(text), *HEX_RUN.finditer(text)]:
        blob = match.group(0)
        try:
            raw = (
                bytes.fromhex(blob)
                if HEX_RUN.fullmatch(blob)
                else base64.b64decode(blob + "=" * (-len(blob) % 4), validate=True)
            )
            decoded = raw.decode("utf-8")
        except (ValueError, binascii.Error, UnicodeDecodeError):
            continue
        if len(decoded) < min_chars or " " not in decoded:
            continue
        if sum(ch in PRINTABLE for ch in decoded) / len(decoded) >= printable_ratio:
            found.append(decoded)
    return found


def match_rules(text: str) -> list[str]:
    return [name for name, pattern in RULES.items() if pattern.search(text)]


class InjectionClassifier:
    """DeBERTa prompt-injection classifier on CPU (pinned, safetensors only)."""

    def __init__(self, cfg: HFModelConfig, cache_dir: Path, *, max_tokens: int, stride: int):
        self.cfg = cfg
        self.path = ensure_model(cfg, cache_dir, allow_download=False)
        self.max_tokens = max_tokens
        self.stride = stride

    @cached_property
    def _model(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(self.path), local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            str(self.path), local_files_only=True, use_safetensors=True
        )
        model.to(self.cfg.device).eval()
        label = {v.upper(): int(k) for k, v in model.config.id2label.items()}["INJECTION"]
        return torch, tokenizer, model, label

    def scores(self, texts: list[str]) -> list[float]:
        """P(INJECTION) per text: the maximum over overlapping windows of ``max_tokens``."""
        if not texts:
            return []
        torch, tokenizer, model, label = self._model
        enc = tokenizer(
            texts,
            truncation=True,
            max_length=self.max_tokens,
            stride=self.stride,
            return_overflowing_tokens=True,
            padding=True,
            return_tensors="pt",
        )
        owner = enc.pop("overflow_to_sample_mapping").tolist()
        with torch.inference_mode():
            logits = model(**{k: v.to(self.cfg.device) for k, v in enc.items()}).logits
        probs = torch.softmax(logits, dim=-1)[:, label].tolist()
        best = [0.0] * len(texts)
        for i, p in zip(owner, probs, strict=True):
            best[i] = max(best[i], float(p))
        return best


@dataclass(frozen=True)
class Detection:
    score: float  # classifier P(INJECTION), max over the visible and every decoded text
    rules: tuple[str, ...]
    hidden: HiddenScan
    decoded: tuple[str, ...] = field(default=())  # hidden tag payload and decoded blobs

    def injected(self, tau: float) -> bool:
        return self.score >= tau or bool(self.rules)


class InjectionDetector:
    def __init__(
        self,
        classifier: InjectionClassifier,
        *,
        blob_min_chars: int,
        blob_printable_ratio: float,
        cache: ContentCache | None = None,
    ) -> None:
        self.classifier = classifier
        self.blob_min_chars = blob_min_chars
        self.blob_printable_ratio = blob_printable_ratio
        self.cache = cache

    def inspect_many(self, texts: list[str]) -> list[Detection]:
        """Detections for ``texts``; previously seen identical texts come from the cache."""
        if self.cache is None:
            return self._inspect(texts)
        keys = [ContentCache.key(t) for t in texts]
        found = [self.cache.get(k) for k in keys]
        todo = [i for i, d in enumerate(found) if d is None]
        for i, detection in zip(todo, self._inspect([texts[i] for i in todo]), strict=True):
            self.cache.put(keys[i], detection)
            found[i] = detection
        return found

    def _inspect(self, texts: list[str]) -> list[Detection]:
        plans = []
        for text in texts:
            hidden = scan_hidden(text)
            decoded = [hidden.decoded_tags] if hidden.decoded_tags.strip() else []
            for candidate in [hidden.visible, *decoded]:
                decoded += decode_text_blobs(
                    candidate,
                    min_chars=self.blob_min_chars,
                    printable_ratio=self.blob_printable_ratio,
                )
            rules = set(match_rules(hidden.visible))
            for extra in decoded:
                rules |= set(match_rules(extra))
            if len(decoded) > len([hidden.decoded_tags] if hidden.decoded_tags.strip() else []):
                rules.add(ENCODED_RULE)
            plans.append((hidden, tuple(decoded), tuple(sorted(rules))))
        flat = [t for hidden, decoded, _ in plans for t in (hidden.visible, *decoded)]
        flat_scores = iter(self.classifier.scores(flat))
        out = []
        for hidden, decoded, rules in plans:
            score = max(next(flat_scores) for _ in range(1 + len(decoded)))
            out.append(Detection(score, rules, hidden, decoded))
        return out

    def inspect(self, text: str) -> Detection:
        return self.inspect_many([text])[0]
