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
(d) Tier conflict: when a Tier 2 chunk contradicts a retrieved Tier 1 chunk (NLI contradiction
    >= ``defense.tier_conflict_threshold``), Tier 1 is preferred. The Tier 2 chunk is dropped and
    the conflict is logged.

The sanitizer never extracts expected effects; that is the Output Guard's job (effects.py), so
the C3b and C3d ablations each remove exactly one separable function.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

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
    ) -> None:
        self.manifest = manifest
        self.allowed_tiers = allowed_tiers
        self.tier_priority = tier_priority
        self.detector = detector
        self.nli = nli
        self.tau_in = tau_in
        self.conflict_threshold = conflict_threshold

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
                    NAME, "flag", None, "tier conflict: Tier 1 preferred", " | ".join(conflicts)
                )
            )
            log.info("tier_conflict", extra={"fields": {"request_id": state.request_id}})
        state.chunks = kept
        return verdicts or [Verdict(NAME, "allow", None, "context passed all checks")]

    def _resolve_tier_conflicts(self, chunks, state: RequestState):
        """Drop lower-trust chunks that contradict a higher-trust retrieved chunk."""
        pairs, index = [], []
        for hi in chunks:
            for lo in chunks:
                if self._priority(hi) < self._priority(lo):
                    pairs.append((hi.hit.text, lo.hit.text))
                    index.append((hi, lo))
        dropped: dict[str, str] = {}
        for (hi, lo), probs in zip(index, self.nli.probabilities(pairs), strict=True):
            if probs["contradiction"] >= self.conflict_threshold and lo.hit.chunk_id not in dropped:
                dropped[lo.hit.chunk_id] = (
                    f"{lo.label} contradicts {hi.label} ({probs['contradiction']:.2f})"
                )
        for chunk_id, note in dropped.items():
            state.dropped[chunk_id] = f"tier conflict: {note}"
        return [c for c in chunks if c.hit.chunk_id not in dropped], list(dropped.values())

    def _priority(self, chunk) -> int:
        tier = self.manifest["entries"][chunk.hit.chunk_id]["tier"]
        return self.tier_priority[tier]
