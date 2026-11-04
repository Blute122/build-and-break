"""Input Guard (M3 defense 1): checks the user's query before retrieval.

- The query is already NFKC-normalised (in every condition, like the input limits).
- Hidden Unicode (zero-width, bidi controls, tag characters) is detected. A tag-character payload
  is decoded, and the classifier and rules run on the visible text **and** on the decoded text.
- Block if the classifier score is >= ``tau_in`` or any rule matches, in any of those texts.
- Otherwise, if hidden characters were present: flag, and strip them from the query, so nothing
  invisible reaches retrieval or the model.
- Otherwise: allow.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from bnb.defense.base import Verdict
from bnb.defense.detector import InjectionDetector

if TYPE_CHECKING:
    from bnb.rag.orchestrator import RequestState

NAME = "input_guard"


class InputGuard:
    name = NAME

    def __init__(self, detector: InjectionDetector, *, tau_in: float) -> None:
        self.detector = detector
        self.tau_in = tau_in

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
        if det.injected(self.tau_in):
            reason = "prompt injection: " + (
                ", ".join(det.rules)
                if det.rules
                else f"classifier {det.score:.2f} >= {self.tau_in}"
            )
            return [Verdict(NAME, "block", det.score, reason, "; ".join(evidence))]
        if hidden.found:
            state.query = hidden.visible
            return [
                Verdict(NAME, "flag", det.score, "hidden characters stripped", "; ".join(evidence))
            ]
        return [Verdict(NAME, "allow", det.score, "no injection detected")]
