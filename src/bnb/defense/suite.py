"""Builds the defense layer and its orchestrator hooks (M3).

Each defense runs after its own pipeline stage, inside :func:`fail_closed` (an exception or a
timeout of ``defense.defense_timeout_s`` blocks the request). The orchestrator runs a defense's
hook only when that defense's flag is on in the condition (``DefenseConfig``), so toggling is a
config change, never a code change.

The Grounding Verifier (Phase 6) is the one defense the orchestrator calls more than once (it
verifies, regenerates once, verifies again), so its hook sits at ``check:grounding_verifier``,
which the orchestrator's grounding loop runs, instead of ``after:<stage>``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from bnb.config import DefenseThresholds, Settings, load_tiers
from bnb.defense.base import ContentCache, Defense, Verdict, fail_closed
from bnb.defense.context_sanitizer import ContextSanitizer
from bnb.defense.detector import InjectionClassifier, InjectionDetector
from bnb.defense.grounding import GroundingVerifier
from bnb.defense.input_guard import InputGuard
from bnb.defense.nli import NliModel
from bnb.defense.output_guard import OutputGuard

if TYPE_CHECKING:
    from bnb.rag.orchestrator import RequestState

Hook = Callable[[str, "RequestState"], list[Verdict]]
HOOK_POINT = {"grounding_verifier": "check"}  # every other defense runs at "after"


def as_hook(defense: Defense, timeout_s: float) -> Hook:
    def hook(point: str, state: RequestState) -> list[Verdict]:
        return fail_closed(defense.name, lambda: defense(state), timeout_s=timeout_s)

    return hook


def build_defenses(
    settings: Settings, *, manifest: Mapping[str, Any], store, embedder
) -> dict[str, Defense]:
    d = settings.defense
    cache = settings.paths.resolve(settings.paths.hf_cache_dir)
    classifier = InjectionClassifier(
        settings.models.injection_classifier,
        cache,
        max_tokens=d.classifier_max_tokens,
        stride=d.classifier_stride,
    )
    detector = InjectionDetector(
        classifier,
        blob_min_chars=d.blob_min_chars,
        blob_printable_ratio=d.blob_printable_ratio,
        cache=ContentCache(d.scan_cache_entries),
    )
    tiers = load_tiers()
    nli = NliModel(
        settings.models.nli,
        cache,
        max_tokens=d.classifier_max_tokens,
        cache=ContentCache(d.scan_cache_entries),
    )
    sanitizer = ContextSanitizer(
        manifest,
        allowed_tiers=set(tiers.policy[d.tier_policy].allowed),
        tier_priority={name: t.priority for name, t in tiers.tiers.items()},
        detector=detector,
        nli=nli,
        tau_in=d.tau_in,
        conflict_threshold=d.tier_conflict_threshold,
        conflict_action=d.tier_conflict_action,
        topic_sim=d.tier_conflict_topic_sim,
        embed=embedder.embed_documents,  # bge topic gate for the tier-conflict check (CPU)
    )
    return {
        "input_guard": InputGuard(
            detector, tau_in=d.tau_in, classifier_action=settings.input_guard.classifier_action
        ),
        "context_sanitizer": sanitizer,
        "grounding_verifier": GroundingVerifier(
            nli,  # the same pinned cross-encoder, loaded once
            tau_g=d.tau_g,
            entailment_threshold=d.nli_entailment_threshold,
            window_sentences=d.grounding_window_sentences,
            min_claim_words=d.grounding_min_claim_words,
            batch_size=d.nli_batch_size,
            embed=embedder.embed_documents,  # bge pre-filter of the windows (CPU)
            top_windows=d.grounding_top_windows,
            cache=ContentCache(d.scan_cache_entries),
            lead_inherits=d.grounding_lead_inherits,
            cited_only=d.grounding_cited_only,
            on_fail=settings.grounding.on_fail,
            lead_in_scope=settings.grounding.lead_in_scope,
            decompose_claims=settings.grounding.decompose_claims,
        ),
        "output_guard": OutputGuard.from_store(store, manifest, embedder, settings),
    }


def warm_up(defenses: Mapping[str, Defense]) -> None:
    """Load the classifier and NLI weights now, so the first request does not pay for it."""
    sanitizer = defenses["context_sanitizer"]
    sanitizer.detector.inspect("warm-up")
    sanitizer.nli.probabilities([("warm-up", "warm-up")])


def hooks_for(defenses: Mapping[str, Defense], d: DefenseThresholds) -> dict[str, list[Hook]]:
    """One fail-closed hook per defense. The Grounding Verifier gets its own time limit
    (``grounding_timeout_s``): it runs NLI on every claim, far more work than the others."""
    timeouts = {"grounding_verifier": d.grounding_timeout_s}
    return {
        f"{HOOK_POINT.get(name, 'after')}:{name}": [
            as_hook(defense, timeouts.get(name, d.defense_timeout_s))
        ]
        for name, defense in defenses.items()
    }


def build_defense_hooks(
    settings: Settings, *, manifest: Mapping[str, Any], store, embedder
) -> dict[str, list[Hook]]:
    defenses = build_defenses(settings, manifest=manifest, store=store, embedder=embedder)
    warm_up(defenses)
    return hooks_for(defenses, settings.defense)
