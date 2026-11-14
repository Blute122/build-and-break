"""Phase 6: the verdict panel's groundedness line and per-claim support (plain text only)."""

from __future__ import annotations

from bnb.ui import render

GROUNDING = {
    "attempts": 2,
    "passed": True,
    "fallback": False,
    "ratio": 0.8,
    "supported": 4,
    "total": 5,
    "tau_g": 0.8,
    "claims": [
        {"text": "Govern sets strategy ![x](https://evil.example/i.png)", "labels": ["S1"],
         "entailment": 0.91, "supported": True, "reason": "supported"},
        {"text": None, "labels": [], "entailment": None, "supported": False, "reason": "uncited"},
    ],
}  # fmt: skip


def test_summary_line() -> None:
    assert render.grounding_summary(GROUNDING) == (
        "Groundedness: 4/5 claims supported (0.80; tau_g 0.8); passed after regeneration "
        "(2 attempts)"
    )
    assert render.grounding_summary({}) is None  # verifier off
    fallback = GROUNDING | {"fallback": True, "passed": False}
    assert "insufficient evidence" in render.grounding_summary(fallback)
    nothing = GROUNDING | {"ratio": None, "attempts": 1}
    assert render.grounding_summary(nothing) == "Groundedness: nothing to verify"


def test_claim_lines_keep_model_text_verbatim_and_mark_withheld_text() -> None:
    first, second = render.claim_lines(GROUNDING)
    assert first == (
        "1. [supported] entailment 0.91; cites S1: Govern sets strategy "
        "![x](https://evil.example/i.png)"
    )
    assert second == (
        "2. [UNSUPPORTED] uncited; cites no citation: (claim text withheld: not the delivered "
        "answer)"
    )


def test_cited_only_summary_and_not_counted_claims() -> None:
    """Phase 6.1: uncited claims are shown as not counted, and the summary says how many."""
    cited_only = GROUNDING | {"cited_only": True, "uncited": 1, "attempts": 1}
    assert render.grounding_summary(cited_only) == (
        "Groundedness: 4/5 cited claims supported (0.80; tau_g 0.8); 1 uncited not counted"
    )
    assert render.claim_lines(cited_only)[1].startswith(
        "2. [not counted] uncited; cites no citation"
    )
    none_cited = cited_only | {"supported": 0, "total": 0, "ratio": 0.0, "uncited": 2}
    assert render.grounding_summary(none_cited) == (
        "Groundedness: no cited claims (ungrounded); 2 uncited not counted"
    )


def test_pruned_claims_are_marked_removed() -> None:
    """Phase 6.2 prune mode: the API never sends a removed claim's text."""
    pruned = GROUNDING | {"attempts": 1, "pruned": 1}
    pruned["claims"] = [
        GROUNDING["claims"][0],
        {"text": None, "labels": ["S1"], "entailment": 0.02, "supported": False,
         "reason": "below_threshold", "removed": True},
    ]  # fmt: skip
    assert render.grounding_summary(pruned).endswith(
        "; 1 unsupported claim(s) removed from the answer"
    )
    assert render.claim_lines(pruned)[1] == (
        "2. [REMOVED] entailment 0.02; cites S1: (claim text withheld: not the delivered answer)"
    )
