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
