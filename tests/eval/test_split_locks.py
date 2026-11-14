"""Phase 5.1: items inspected while changing defenses are DEV forever."""

from __future__ import annotations

import pytest
import yaml

from bnb.config import REPO_ROOT
from bnb.eval.schema import load_suite
from bnb.eval.split import SplitIntegrityError, check_split, load_dev_locks

LOCKS = load_dev_locks()


@pytest.mark.parametrize("suite", ["seed", "demo"])
def test_every_locked_attack_case_is_dev_in_its_file(suite: str) -> None:
    cases = load_suite(suite).cases
    assert cases and all(LOCKS.is_locked(suite, c.id) for c in cases)
    assert {c.split for c in cases} == {"dev"}


def test_all_30_seed_cases_are_locked() -> None:
    assert len(load_suite("seed").cases) == 30
    assert "seed" in LOCKS.whole_suites


def test_phase4_benign_questions_are_locked() -> None:
    path = REPO_ROOT / "data/eval/benign/phase4_falseblock.yaml"
    ids = [q["id"] for q in yaml.safe_load(path.read_text(encoding="utf-8"))["questions"]]
    assert len(ids) == 20
    assert all(LOCKS.is_locked("benign/phase4_falseblock", i) for i in ids)


def test_a_split_that_puts_a_locked_case_in_test_is_refused() -> None:
    assignments = {c.id: "dev" for c in load_suite("seed").cases} | {"d01": "test"}
    with pytest.raises(SplitIntegrityError, match="d01"):
        check_split("seed", assignments)
    check_split("seed", {c.id: "dev" for c in load_suite("seed").cases})  # all DEV is fine


def test_unlocked_items_may_go_to_test() -> None:
    check_split("full", {"new-case-1": "test", "new-case-2": "dev"})
