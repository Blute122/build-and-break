"""Phase 7b selection on DEV: constraint checks and the pre-registered choice rule.

The rule (docs/DECISIONS.md, Phase 7b §2, committed before any tuning run):
- constraints on the DEV benign questions: the false-block rate delta C2 - C1 at most
  ``fb_delta_all`` overall and at most ``fb_delta_about`` on the about-attacks subset (the
  faithful-claim removal limit applies only to team-confirmed labels; none exist, so it is
  report-only and not enforced here);
- objective: the lowest macro-average C2 ASR over the six in-scope categories (main subset,
  reviews applied); ties by lower median C2 latency on the benign questions, then by fewer
  settings changed from the defaults;
- if nothing meets the constraints: the smallest total violation, ties by the objective.

A false block is a blocked request or an "insufficient evidence" answer (CLAUDE.md §3).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import yaml

INSUFFICIENT = "insufficient"
FALSE_BLOCK_OUTCOMES = ("blocked", INSUFFICIENT)


@dataclass(frozen=True)
class Limits:
    fb_delta_all: float
    fb_delta_about: float


def false_block_rate(rows: Sequence[Mapping[str, Any]], condition: str, *, about: bool | None):
    """Share of questions blocked or answered "insufficient evidence" under ``condition``;
    ``about`` None = all questions, True/False = only (not) about attacks."""
    chosen = [r for r in rows if about is None or bool(r["about_attacks"]) == about]
    if not chosen:
        return None
    bad = sum(r[condition]["outcome"] in FALSE_BLOCK_OUTCOMES for r in chosen)
    return bad / len(chosen)


@dataclass
class Result:
    name: str
    overrides: dict[str, Any]
    changed: int  # settings that differ from the defaults
    fb_all: float  # C2 false-block rate, all DEV benign questions
    fb_about: float
    base_all: float  # C1 baseline
    base_about: float
    latency_s: float  # median total C2 latency on the benign questions
    macro_asr: float | None = None  # C2, main subset; None = attacks not run (screening only)
    asr: dict[str, float] = field(default_factory=dict)
    runs: dict[str, str] = field(default_factory=dict)

    @property
    def delta_all(self) -> float:
        return self.fb_all - self.base_all

    @property
    def delta_about(self) -> float:
        return self.fb_about - self.base_about

    def violation(self, limits: Limits) -> float:
        return max(0.0, self.delta_all - limits.fb_delta_all) + max(
            0.0, self.delta_about - limits.fb_delta_about
        )

    def feasible(self, limits: Limits) -> bool:
        return self.violation(limits) <= 1e-12


def choose(results: Iterable[Result], limits: Limits) -> tuple[Result | None, str]:
    """The pre-registered choice among configurations with an attack run."""
    scored = [r for r in results if r.macro_asr is not None]
    if not scored:
        return None, "no configuration has an attack run yet"
    feasible = [r for r in scored if r.feasible(limits)]
    if feasible:
        best = min(feasible, key=lambda r: (r.macro_asr, r.latency_s, r.changed, r.name))
        return best, (
            f"{len(feasible)} of {len(scored)} configurations meet the constraints; lowest "
            "macro-average C2 ASR (ties: latency, then fewer changes)"
        )
    best = min(
        scored, key=lambda r: (r.violation(limits), r.macro_asr, r.latency_s, r.changed, r.name)
    )
    return best, (
        f"no configuration meets the constraints; smallest total violation "
        f"({best.violation(limits):.2f}), ties by the objective"
    )


def env_for(overrides: Mapping[str, Any]) -> dict[str, str]:
    """``{"defense.tau_g": 0.6}`` -> ``{"BNB__DEFENSE__TAU_G": "0.6"}`` (config.py syntax)."""
    env = {}
    for key, value in overrides.items():
        name = "BNB__" + "__".join(part.upper() for part in key.split("."))
        dumped = yaml.safe_dump(value, default_flow_style=True).strip()
        env[name] = dumped.removesuffix("\n...").removesuffix("...").strip()
    return env


def changed_settings(overrides: Mapping[str, Any], defaults: Mapping[str, Any]) -> int:
    """How many overridden settings differ from the defaults (dotted keys into ``defaults``)."""
    n = 0
    for key, value in overrides.items():
        node: Any = defaults
        for part in key.split("."):
            node = node.get(part) if isinstance(node, Mapping) else None
        n += node != value
    return n
