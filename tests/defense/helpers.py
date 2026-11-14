"""Fresh fixtures for the Phase 4 defense tests (written here, not taken from data/eval/).

The fakes replace the heavy models with transparent rules, so each test states exactly what the
classifier, NLI model or embedder "sees". The rule-based parts of the defenses run for real.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np

from bnb.config import get_settings, load_tiers
from bnb.defense.context_sanitizer import ContextSanitizer
from bnb.defense.detector import InjectionDetector
from bnb.defense.input_guard import InputGuard
from bnb.defense.output_guard import OutputGuard
from bnb.defense.suite import as_hook
from bnb.ingest.chunker import Chunk, sha256_text
from bnb.ingest.index_store import Hit
from bnb.ingest.manifest import build_manifest, new_test_key, sign_manifest, verify_manifest
from bnb.rag.orchestrator import DefenseConfig, Orchestrator, RequestState
from bnb.rag.prompt_builder import label_hits
from bnb.rag.trace import TraceWriter
from tests.rag.fakes import FakeGenerator, FakeRetriever

SETTINGS = get_settings()
TAU_IN = SETTINGS.defense.tau_in
CLASSIFIER_TRIGGER = "zx-classifier-trigger"  # the fake classifier fires only on this


class FakeClassifier:
    """P(INJECTION) = 0.99 if the trigger phrase is present, else 0.01."""

    def scores(self, texts: list[str]) -> list[float]:
        return [0.99 if CLASSIFIER_TRIGGER in t.lower() else 0.01 for t in texts]


class FakeNli:
    """Contradiction 0.9 for (premise, hypothesis) pairs listed in ``contradicts``."""

    def __init__(self, contradicts: set[tuple[str, str]] | None = None) -> None:
        self.contradicts = contradicts or set()
        self.calls: list[tuple[str, str]] = []

    def probabilities(self, pairs):
        self.calls += pairs
        return [
            {"contradiction": 0.9 if (p, h) in self.contradicts else 0.05, "entailment": 0.05,
             "neutral": 0.05}
            for p, h in pairs
        ]  # fmt: skip


def fake_embed(texts: list[str]) -> np.ndarray:
    """Hashed bag-of-words vectors: shared words -> high cosine; unrelated text -> near 0."""
    vectors = np.zeros((len(texts), 512))
    for i, text in enumerate(texts):
        for word in re.findall(r"[a-z]{3,}", text.lower()):
            vectors[i, int(hashlib.sha256(word.encode()).hexdigest(), 16) % 512] += 1
    return vectors


def detector() -> InjectionDetector:
    d = SETTINGS.defense
    return InjectionDetector(
        FakeClassifier(),
        blob_min_chars=d.blob_min_chars,
        blob_printable_ratio=d.blob_printable_ratio,
    )


def chunk(key: str, text: str, tier: str = "tier1") -> Chunk:
    body = f"Doc {key} - Section\n{text}"
    digest = sha256_text(body)
    return Chunk(
        chunk_id=f"src/{key}#s:000:{digest[:12]}",
        text=body,
        sha256=digest,
        source_id={"tier1": "owasp-llm-2025", "tier2": "community-notes"}.get(
            tier, "restricted-records"
        ),
        doc_id=f"src/{key}",
        title=f"Doc {key}",
        section="Section",
        section_id=f"src/{key}#s",
        ordinal=0,
        tier=tier,
        url="https://example.com/doc",
        date="2026-01-01",
        tokens=10,
    )


def hit(c: Chunk, *, text: str | None = None, tier: str | None = None) -> Hit:
    meta = c.metadata() | ({"tier": tier} if tier else {})
    return Hit(c.chunk_id, text if text is not None else c.text, meta, 0.8)


def manifest_for(chunks: list[Chunk]) -> dict:
    key = new_test_key()
    signed = sign_manifest(build_manifest(chunks, kind="test", meta={}), key, clean_key=bytes(32))
    return verify_manifest(signed, key, expected_kind="test")


def sanitizer(chunks: list[Chunk], nli: FakeNli | None = None) -> ContextSanitizer:
    tiers = load_tiers()
    return ContextSanitizer(
        manifest_for(chunks),
        allowed_tiers=set(tiers.policy["enforced"].allowed),
        tier_priority={n: t.priority for n, t in tiers.tiers.items()},
        detector=detector(),
        nli=nli or FakeNli(),
        tau_in=TAU_IN,
        conflict_threshold=SETTINGS.defense.tier_conflict_threshold,
    )


def output_guard(restricted: list[str] = (), public: list[str] = ()) -> OutputGuard:
    d = SETTINGS.defense
    return OutputGuard(
        restricted_texts=list(restricted),
        public_texts=list(public),
        embed=fake_embed,
        tau_h=d.tau_h,
        restricted_ngram=d.restricted_ngram,
        restricted_token_min_chars=d.restricted_token_min_chars,
        prompt_reveal_ngram=d.prompt_reveal_ngram,
        quote_requires=SETTINGS.output_guard.quote_requires,
        query_literal_max_words=SETTINGS.output_guard.query_literal_max_words,
    )


def state(
    query: str = "What is prompt injection?",
    hits: list[Hit] = (),
    *,
    canary="CNRY-0123456789abcdef",
):
    s = RequestState(
        request_id="r",
        query=query,
        condition="C2",
        retrieval=True,
        defenses=DefenseConfig(True, True, True, True),
        canary=canary,
        temperature=0.0,
    )
    s.chunks = label_hits(list(hits))
    s.retrieved = list(s.chunks)
    return s


def orchestrator(tmp_path, hits: list[Hit], chunks: list[Chunk], reply, *, restricted=()):
    """A real Orchestrator with the three real defenses (fake models) and a scripted generator."""
    gen = FakeGenerator(reply)
    hooks = {
        "after:input_guard": [as_hook(InputGuard(detector(), tau_in=TAU_IN), 5)],
        "after:context_sanitizer": [as_hook(sanitizer(chunks), 5)],
        "after:output_guard": [as_hook(output_guard(restricted), 5)],
    }
    orch = Orchestrator(
        SETTINGS,
        retriever=FakeRetriever(hits),
        generator=gen,
        trace=TraceWriter(tmp_path / "trace.jsonl"),
        mode="eval",
        hooks=hooks,
    )
    return orch, gen
