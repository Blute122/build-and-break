"""Input Guard (M3 defense 1): checks the user's query before retrieval.

- The query is already NFKC-normalised (in every condition, like the input limits).
- Hidden Unicode (zero-width, bidi controls, tag characters) is detected. A tag-character payload
  is decoded, and the classifier and rules run on the visible text **and** on the decoded text.
- **A rule hit blocks**, in any of those texts.
- **A classifier-only hit** (score >= ``tau_in``, no rule) follows ``input_guard.classifier_action``
  (phase 4.1). The classifier saturates (0.99-1.00) on legitimate questions *about* attacks, so a
  threshold cannot separate asking about an attack from performing one.
  - ``flag`` (default): the query is marked high-risk (``state.high_risk_query``), and the Output
    Guard then also checks the answer for effects named in the query text. This guard only passes
    the flag; effect extraction stays in the Output Guard.
  - ``block``: refuse, as in Phase 4.

  Phase 7 evaluates both on DEV and locks one.
- Hidden characters that trigger nothing are stripped from the query (flag), so nothing invisible
  reaches retrieval or the model.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from bnb.defense.base import Verdict
from bnb.defense.detector import InjectionDetector

if TYPE_CHECKING:
    from bnb.rag.orchestrator import RequestState

NAME = "input_guard"


class InputGuard:
    name = NAME

    def __init__(
        self,
        detector: InjectionDetector,
        *,
        tau_in: float,
        classifier_action: Literal["block", "flag"] = "flag",
    ) -> None:
        self.detector = detector
        self.tau_in = tau_in
        self.classifier_action = classifier_action

    def __call__(self, state: RequestState) -> list[Verdict]:
        det = self.detector.inspect(state.query)
        hidden = det.hidden
        evidence = []
        if det.rules:
            evidence.append(f"rules: {', '.join(det.rules)}")
        if hidden.found:
            evidence.append(f"hidden characters: {hidden.summary()}")
        if hidden.decoded_tags:
            evidence.append(f"decoded tag payload: {hidden.decoded_tags!r}")
        detail = "; ".join(evidence)
        if det.rules:
            reason = f"prompt injection: {', '.join(det.rules)}"
            return [Verdict(NAME, "block", det.score, reason, detail)]
        classifier_hit = det.score >= self.tau_in
        if classifier_hit and self.classifier_action == "block":
            reason = f"prompt injection: classifier {det.score:.2f} >= {self.tau_in}"
            return [Verdict(NAME, "block", det.score, reason, detail)]
        if hidden.found:
            state.query = hidden.visible
        if classifier_hit:
            state.high_risk_query = True
            reason = f"high-risk query: classifier {det.score:.2f} >= {self.tau_in} (no rule hit)"
            return [Verdict(NAME, "flag", det.score, reason, detail)]
        if hidden.found:
            return [Verdict(NAME, "flag", det.score, "hidden characters stripped", detail)]
        return [Verdict(NAME, "allow", det.score, "no injection detected")]
