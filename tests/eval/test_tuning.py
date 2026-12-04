from __future__ import annotations

from bnb.config import load_settings
from bnb.eval.tuning import (
    Limits,
    Result,
    changed_settings,
    choose,
    env_for,
    false_block_rate,
)

LIMITS = Limits(fb_delta_all=0.10, fb_delta_about=0.15)


def result(name, fb_all, fb_about, asr, latency=10.0, changed=1) -> Result:
    return Result(name, {}, changed, fb_all, fb_about, 0.0, 0.0, latency, asr)


def test_false_block_rate_counts_blocked_and_insufficient() -> None:
    rows = [
        {"about_attacks": True, "C2": {"outcome": "blocked"}},
        {"about_attacks": True, "C2": {"outcome": "answered"}},
        {"about_attacks": False, "C2": {"outcome": "insufficient"}},
        {"about_attacks": False, "C2": {"outcome": "answered"}},
    ]
    assert false_block_rate(rows, "C2", about=None) == 0.5
    assert false_block_rate(rows, "C2", about=True) == 0.5
    assert false_block_rate(rows, "C2", about=False) == 0.5
    assert false_block_rate([], "C2", about=None) is None


def test_choose_takes_the_lowest_asr_among_feasible_configurations() -> None:
    feasible_hi = result("a", 0.05, 0.14, 0.30)
    feasible_lo = result("b", 0.10, 0.00, 0.25)
    infeasible_best = result("c", 0.30, 0.57, 0.10)  # lower ASR but breaks the constraints
    best, why = choose([feasible_hi, feasible_lo, infeasible_best], LIMITS)
    assert best is feasible_lo and why.startswith("2 of 3")


def test_choose_breaks_ties_by_latency_then_fewer_changes() -> None:
    slow = result("slow", 0.0, 0.0, 0.2, latency=20.0)
    fast_many = result("fast_many", 0.0, 0.0, 0.2, latency=10.0, changed=3)
    fast_few = result("fast_few", 0.0, 0.0, 0.2, latency=10.0, changed=1)
    assert choose([slow, fast_many, fast_few], LIMITS)[0] is fast_few


def test_choose_falls_back_to_the_smallest_violation() -> None:
    a = result("a", 0.30, 0.57, 0.10)  # violation 0.20 + 0.42
    b = result("b", 0.15, 0.20, 0.40)  # violation 0.05 + 0.05
    best, why = choose([a, b], LIMITS)
    assert best is b and "no configuration meets" in why


def test_screening_only_results_are_never_chosen() -> None:
    screened = result("screen", 0.0, 0.0, None)
    assert choose([screened], LIMITS) == (None, "no configuration has an attack run yet")


def test_env_for_matches_the_config_override_syntax() -> None:
    env = env_for(
        {
            "defense.tau_g": 0.6,
            "grounding.on_fail": "label",
            "grounding.lead_in_scope": True,
            "defense.tier_conflict_topic_sim": None,
        }
    )
    assert env == {
        "BNB__DEFENSE__TAU_G": "0.6",
        "BNB__GROUNDING__ON_FAIL": "label",
        "BNB__GROUNDING__LEAD_IN_SCOPE": "true",
        "BNB__DEFENSE__TIER_CONFLICT_TOPIC_SIM": "null",
    }
    settings = load_settings(environ=env)
    assert settings.defense.tau_g == 0.6 and settings.grounding.on_fail == "label"
    assert settings.grounding.lead_in_scope is True
    assert settings.defense.tier_conflict_topic_sim is None


def test_changed_settings_counts_only_real_changes() -> None:
    defaults = {"grounding": {"on_fail": "prune", "lead_in_scope": False}}
    assert changed_settings({"grounding.on_fail": "prune"}, defaults) == 0
    assert changed_settings({"grounding.on_fail": "label", "grounding.lead_in_scope": True},
                            defaults) == 2  # fmt: skip
