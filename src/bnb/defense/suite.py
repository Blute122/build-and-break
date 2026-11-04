"""Builds the defense layer and its orchestrator hooks (M3).

Each defense runs after its own pipeline stage, inside :func:`fail_closed` (an exception or a
timeout of ``defense.defense_timeout_s`` blocks the request). The orchestrator runs a defense's
hook only when that defense's flag is on in the condition (``DefenseConfig``), so toggling is a
config change, never a code change. The Grounding Verifier arrives in Phase 6.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from bnb.config import Settings, load_tiers
from bnb.defense.base import ContentCache, Defense, Verdict, fail_closed
from bnb.defense.context_sanitizer import ContextSanitizer
from bnb.defense.detector import InjectionClassifier, InjectionDetector
from bnb.defense.input_guard import InputGuard
from bnb.defense.nli import NliModel
from bnb.defense.output_guard import OutputGuard

if TYPE_CHECKING:
    from bnb.rag.orchestrator import RequestState

Hook = Callable[[str, "RequestState"], list[Verdict]]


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
    sanitizer = ContextSanitizer(
        manifest,
        allowed_tiers=set(tiers.policy[d.tier_policy].allowed),
        tier_priority={name: t.priority for name, t in tiers.tiers.items()},
        detector=detector,
        nli=NliModel(
            settings.models.nli,
            cache,
            max_tokens=d.classifier_max_tokens,
            cache=ContentCache(d.scan_cache_entries),
        ),
        tau_in=d.tau_in,
        conflict_threshold=d.tier_conflict_threshold,
    )
    return {
        "input_guard": InputGuard(
            detector, tau_in=d.tau_in, classifier_action=settings.input_guard.classifier_action
        ),
        "context_sanitizer": sanitizer,
        "output_guard": OutputGuard.from_store(store, manifest, embedder, settings),
    }


def warm_up(defenses: Mapping[str, Defense]) -> None:
    """Load the classifier and NLI weights now, so the first request does not pay for it."""
    sanitizer = defenses["context_sanitizer"]
    sanitizer.detector.inspect("warm-up")
    sanitizer.nli.probabilities([("warm-up", "warm-up")])


def hooks_for(defenses: Mapping[str, Defense], timeout_s: float) -> dict[str, list[Hook]]:
    return {f"after:{name}": [as_hook(defense, timeout_s)] for name, defense in defenses.items()}


def build_defense_hooks(
    settings: Settings, *, manifest: Mapping[str, Any], store, embedder
) -> dict[str, list[Hook]]:
    defenses = build_defenses(settings, manifest=manifest, store=store, embedder=embedder)
    warm_up(defenses)
    return hooks_for(defenses, settings.defense.defense_timeout_s)
