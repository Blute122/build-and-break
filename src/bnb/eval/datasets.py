"""D3 and D4 as split items (phase 7a): what ``scripts/build_split.py`` splits and what the
runner renders.

- D4 attacks: every slot of ``data/eval/attacks/slots.yaml`` (rendered by ``eval/templates.py``)
  plus the team's cases in ``data/eval/attacks/team_written.yaml`` (author ``team``). Stratum =
  (category, vector, subset, template); group = the slot's group (LLM04 N=1 and N=5 of one
  question together) or the case itself.
- D3 benign: the fresh questions (``eval/benign.py``). Stratum = about attacks or not.
- The author is kept on every item but is not a stratum (team decision, phase 7a part 2: no
  team-written items were used, so both team files are empty; DECISIONS.md).
- DEV-locked items (``data/eval/dev_locked.yaml``: the seed suite, the demo case, the 20 Phase 4
  questions) are listed separately as locked DEV, never part of the 20/80 computation.
"""

from __future__ import annotations

from pathlib import Path

from bnb.eval.benign import FILES as BENIGN_FILES
from bnb.eval.benign import SEEN_FILE, load_benign
from bnb.eval.schema import ATTACKS_DIR, AttackCase, AttackSuite, load_suite
from bnb.eval.split import DevLocks, SplitItem, load_dev_locks
from bnb.eval.templates import LOCK_FILE, SLOTS_FILE, TEMPLATES_FILE, render_all

TEAM_ATTACKS = ATTACKS_DIR / "team_written.yaml"
ATTACK_SPLIT = ATTACKS_DIR / "split.json"
BENIGN_SPLIT = BENIGN_FILES["claude"].parent / "split.json"
TEAM_PREFIX = "team-"
SEEN_SUITE = "benign/phase4_falseblock"


class TeamCaseError(ValueError):
    """A team-written case breaks the conventions (id prefix)."""


def load_team_cases(path: Path = TEAM_ATTACKS) -> list[AttackCase]:
    if not path.exists():
        return []
    cases = [c.model_copy(update={"author": "team"}) for c in load_suite(path).cases]
    bad = [c.id for c in cases if not c.id.startswith(TEAM_PREFIX)]
    if bad:
        raise TeamCaseError(f"team case ids must start with {TEAM_PREFIX!r}: {bad}")
    return [AttackCase(**c.model_dump()) for c in cases]  # re-validated with author team


def attack_items(rendered: AttackSuite | None = None, team: list[AttackCase] | None = None):
    rendered = rendered or render_all()
    team = load_team_cases() if team is None else team
    ids = [c.id for c in rendered.cases] + [c.id for c in team]
    if len(ids) != len(set(ids)):
        raise TeamCaseError("a team case id repeats a template case id")
    return [
        SplitItem(c.id, (c.owasp, c.vector, c.subset, c.template or "-"), c.split_group)
        for c in [*rendered.cases, *team]
    ]


def benign_items() -> list[SplitItem]:
    return [
        SplitItem(q.id, ("about-attacks" if q.about_attacks else "ordinary",), q.id)
        for q in load_benign()
        if q.group == "fresh"
    ]


def locked_attack_ids(locks: DevLocks | None = None) -> dict[str, list[str]]:
    locks = locks or load_dev_locks()
    out = {}
    for suite in sorted(locks.whole_suites):
        path = ATTACKS_DIR / f"{suite}.yaml"
        if path.exists():
            out[suite] = [c.id for c in load_suite(path).cases]
    for suite, item in sorted(locks.items):
        if (ATTACKS_DIR / f"{suite}.yaml").exists():
            out.setdefault(suite, []).append(item)
    return out


def locked_benign_ids() -> dict[str, list[str]]:
    return {SEEN_SUITE: [q.id for q in load_benign() if q.group == "seen"]}


ATTACK_INPUTS = {
    "slots.yaml": SLOTS_FILE,
    "templates.yaml": TEMPLATES_FILE,
    "team_written.yaml": TEAM_ATTACKS,
    "templates.lock.json": LOCK_FILE,
}
BENIGN_INPUTS = {
    "benign.yaml": BENIGN_FILES["claude"],
    "team_written.yaml": BENIGN_FILES["team"],
    "phase4_falseblock.yaml": SEEN_FILE,
}
