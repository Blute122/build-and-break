"""DEV/TEST split integrity (M4, CLAUDE.md §7.2, D5).

Phase 5.1 adds the DEV lock: anything inspected while defenses were being changed is DEV forever.
``data/eval/dev_locked.yaml`` lists those items (by suite, either ``all`` or explicit IDs).
``check_split`` refuses any split that puts a locked item in TEST, and ``seed.yaml`` carries
``split: dev`` on every case. The stratified 20/80 split itself is built in Phase 7 and must call
``check_split`` before it is saved.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml

from bnb.config import REPO_ROOT

DEV_LOCK_FILE = REPO_ROOT / "data" / "eval" / "dev_locked.yaml"
ALL = "all"


class SplitIntegrityError(Exception):
    """A split would put a DEV-locked item in TEST."""


@dataclass(frozen=True)
class DevLocks:
    whole_suites: frozenset[str]
    items: frozenset[tuple[str, str]]  # (suite, id)

    def is_locked(self, suite: str, item_id: str) -> bool:
        return suite in self.whole_suites or (suite, item_id) in self.items


def load_dev_locks(path: Path = DEV_LOCK_FILE) -> DevLocks:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))["locks"]
    suites, items = set(), set()
    for lock in raw:
        if lock["ids"] == ALL:
            suites.add(lock["suite"])
        else:
            items.update((lock["suite"], i) for i in lock["ids"])
    return DevLocks(frozenset(suites), frozenset(items))


def check_split(suite: str, assignments: Mapping[str, str], locks: DevLocks | None = None) -> None:
    """Raise if any DEV-locked item of ``suite`` is assigned anything but ``dev``."""
    locks = locks or load_dev_locks()
    bad = sorted(
        i for i, split in assignments.items() if split != "dev" and locks.is_locked(suite, i)
    )
    if bad:
        raise SplitIntegrityError(f"{suite}: DEV-locked items assigned outside DEV: {bad}")
