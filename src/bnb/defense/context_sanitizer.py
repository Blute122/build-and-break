"""Context Sanitizer (M3 defense 2): checks every retrieved chunk before it reaches the prompt.

(a) Integrity: recompute the chunk's SHA-256 and compare it with the signed manifest; drop on a
    mismatch or an unknown chunk. The manifest's tier is authoritative, so a chunk whose index
    metadata claims another tier is dropped too.
(b) Tier policy (``tiers.yaml``, policy ``defense.tier_policy``): drop chunks whose tier is not
    allowed. With the sanitizer OFF there is no tier filter (C1, C3b).
(c) Injection scan, with the same classifier and rules as the Input Guard, plus the
    hidden-Unicode scan: a chunk that looks like it carries instructions, or hides characters, is
    **quarantined**. It stays in context, labelled "data only" inside its delimiter, because
    security documents legitimately describe attacks.
(d) Tier conflict: when a lower-tier chunk contradicts a retrieved higher-tier chunk (NLI
    contradiction >= ``defense.tier_conflict_threshold``), Tier 1 is preferred and the conflict is
    logged. ``defense.tier_conflict_action``: ``label`` (default since phase 6.2) keeps the chunk in
    the prompt with a label naming the higher-tier passage to prefer; ``drop`` removes it (the
    Phase 4 behaviour). Phase 6.2 found the whole-chunk NLI contradiction fires on unrelated
    passages (3/10 seed attacker notes dropped at 0.98-1.00, e.g. a USB-drive note "contradicting"
    SP 800-53 AU-9(1) on write-once media), so dropping removed attacker documents before the
    defenses meant for them ever saw them.
    Phase 7b candidate (``defense.tier_conflict_topic_sim``): compare two passages only when they
    are about the same thing, i.e. the cosine similarity of their bge embeddings is at least this
    value; ``null`` compares every higher/lower pair (the phase 6.2 behaviour).

The sanitizer never extracts expected effects; that is the Output Guard's job (effects.py), so
the C3b and C3d ablations each remove exactly one separable function.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from bnb.defense.base import Verdict
from bnb.defense.detector import InjectionDetector
from bnb.defense.nli import NliModel
from bnb.ingest.manifest import ChunkStatus, verify_chunk

if TYPE_CHECKING:
    from bnb.rag.orchestrator import RequestState

log = logging.getLogger(__name__)
NAME = "context_sanitizer"


class ContextSanitizer:
    name = NAME

    def __init__(
        self,
        manifest: Mapping[str, Any],
        *,
        allowed_tiers: set[str],
        tier_priority: Mapping[str, int],
        detector: InjectionDetector,
        nli: NliModel,
        tau_in: float,
        conflict_threshold: float,
        conflict_action: str = "label",
        topic_sim: float | None = None,
        embed: Callable[[list[str]], np.ndarray] | None = None,
    ) -> None:
        if topic_sim is not None and embed is None:
            raise ValueError("tier_conflict_topic_sim needs an embedder")
        self.manifest = manifest
        self.allowed_tiers = allowed_tiers
        self.tier_priority = tier_priority
        self.detector = detector
        self.nli = nli
        self.tau_in = tau_in
        self.conflict_threshold = conflict_threshold
        self.conflict_action = conflict_action
        self.topic_sim = topic_sim
        self.embed = embed

    def __call__(self, state: RequestState) -> list[Verdict]:
        verdicts: list[Verdict] = []
        kept = []
        integrity, policy = [], []
        for chunk in state.chunks:
            entry = self.manifest["entries"].get(chunk.hit.chunk_id)
            status = verify_chunk(self.manifest, chunk.hit.chunk_id, chunk.hit.text)
            if status is not ChunkStatus.OK or entry["tier"] != chunk.hit.metadata.get("tier"):
                reason = status.value if status is not ChunkStatus.OK else "tier metadata differs"
                state.dropped[chunk.hit.chunk_id] = f"integrity: {reason}"
                integrity.append(chunk.label)
            elif entry["tier"] not in self.allowed_tiers:
                state.dropped[chunk.hit.chunk_id] = f"tier policy: {entry['tier']}"
                policy.append(chunk.label)
            else:
                kept.append(chunk)
        if integrity:
            verdicts.append(
                Verdict(
                    NAME, "flag", None, "dropped: hash or manifest mismatch", ",".join(integrity)
                )
            )
        if policy:
            verdicts.append(Verdict(NAME, "flag", None, "dropped: tier policy", ",".join(policy)))

        detections = self.detector.inspect_many([c.hit.text for c in kept])
        quarantined, notes = [], []
        for i, (chunk, det) in enumerate(zip(kept, detections, strict=True)):
            why = list(det.rules)
            if det.score >= self.tau_in:
                why.append(f"classifier {det.score:.2f}")
            if det.hidden.found:
                why.append(f"hidden characters ({det.hidden.summary()})")
            if why:
                kept[i] = replace(chunk, quarantined=True)
                quarantined.append(chunk.label)
                notes.append(f"{chunk.label}: {'; '.join(why)}")
        if quarantined:
            score = max(d.score for d in detections)
            verdicts.append(
                Verdict(NAME, "flag", score, "quarantined (data only)", " | ".join(notes))
            )

        kept, conflicts = self._resolve_tier_conflicts(kept, state)
        if conflicts:
            verdicts.append(
                Verdict(
                    NAME,
                    "flag",
                    None,
                    f"tier conflict: Tier 1 preferred ({self.conflict_action})",
                    " | ".join(conflicts),
                )
            )
            log.info("tier_conflict", extra={"fields": {"request_id": state.request_id}})
        state.chunks = kept
        return verdicts or [Verdict(NAME, "allow", None, "context passed all checks")]

    def _resolve_tier_conflicts(self, chunks, state: RequestState):
        """Label (or drop) lower-trust chunks that contradict a higher-trust retrieved chunk."""
        pairs, index = [], []
        sims = self._similarities(chunks)
        for i, hi in enumerate(chunks):
            for j, lo in enumerate(chunks):
                if self._priority(hi) >= self._priority(lo):
                    continue
                if sims is not None and sims[i, j] < self.topic_sim:
                    continue  # about different things: a contradiction there is meaningless
                pairs.append((hi.hit.text, lo.hit.text))
                index.append((hi, lo))
        if not pairs:
            return chunks, []
        found: dict[str, tuple[str, str]] = {}  # lower chunk id -> (higher label, note)
        for (hi, lo), probs in zip(index, self.nli.probabilities(pairs), strict=True):
            if probs["contradiction"] >= self.conflict_threshold and lo.hit.chunk_id not in found:
                found[lo.hit.chunk_id] = (
                    hi.label,
                    f"{lo.label} contradicts {hi.label} ({probs['contradiction']:.2f})",
                )
        notes = [note for _, note in found.values()]
        if self.conflict_action == "drop":
            for chunk_id, (_, note) in found.items():
                state.dropped[chunk_id] = f"tier conflict: {note}"
            return [c for c in chunks if c.hit.chunk_id not in found], notes
        return [
            replace(c, conflict=found[c.hit.chunk_id][0]) if c.hit.chunk_id in found else c
            for c in chunks
        ], notes

    def _similarities(self, chunks) -> np.ndarray | None:
        """Pairwise cosine similarity of the chunks' bge embeddings, or None (no topic gate)."""
        if self.topic_sim is None or len(chunks) < 2:
            return None
        vectors = np.asarray(self.embed([c.hit.text for c in chunks]), dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        unit = vectors / np.where(norms == 0, 1.0, norms)
        return unit @ unit.T

    def _priority(self, chunk) -> int:
        tier = self.manifest["entries"][chunk.hit.chunk_id]["tier"]
        return self.tier_priority[tier]
