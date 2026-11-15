"""DEV/TEST split integrity (M4, CLAUDE.md §7.2, D5).

Phase 5.1 adds the DEV lock: anything inspected while defenses were being changed is DEV forever.
``data/eval/dev_locked.yaml`` lists those items (by suite, either ``all`` or explicit IDs).
``check_split`` refuses any split that puts a locked item in TEST, and ``seed.yaml`` carries
``split: dev`` on every case. The stratified 20/80 split itself is built in Phase 7 and must call
``check_split`` before it is saved (``write_split`` does).
"""

from __future__ import annotations

import hashlib
import json
import random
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


# --- the stratified 20/80 split (phase 7a) ---------------------------------------------------
#
# Items are split by GROUP (cases that share a target, e.g. the N=1 and N=5 poisoning cases of
# one question, stay together) within each STRATUM (the category and the author, plus finer
# keys such as the template, so that every template has DEV cases to be strengthened on). Per
# stratum, round(dev_fraction x groups) groups go to DEV (at least one when there are three or
# more), chosen by a seeded shuffle; the rest go to TEST. The DEV-locked items (the 30 seed
# cases, the demo case, the 20 Phase 4 questions) are listed in the split file as locked DEV
# and are not part of the 20/80 computation, so they never count toward TEST.
#
# The split file is immutable: ``write_split`` refuses to overwrite it; ``force`` needs a
# reason and appends an entry to the split log.

SPLIT_LOG = REPO_ROOT / "data" / "eval" / "split_log.jsonl"
SPLITS = ("dev", "test")


@dataclass(frozen=True)
class SplitItem:
    id: str
    stratum: tuple[str, ...]
    group: str


def dev_groups(n_groups: int, dev_fraction: float) -> int:
    n = round(dev_fraction * n_groups)
    return max(n, 1) if n_groups >= 3 else n


def assign(items: list[SplitItem], *, dev_fraction: float, seed: int) -> dict[str, str]:
    """{item id: dev | test}, stratified by ``stratum``, whole groups at a time, seeded."""
    ids = [i.id for i in items]
    if len(ids) != len(set(ids)):
        raise SplitIntegrityError("duplicate item ids")
    strata: dict[tuple[str, ...], dict[str, list[str]]] = {}
    for item in items:
        strata.setdefault(item.stratum, {}).setdefault(item.group, []).append(item.id)
    groups_seen: dict[str, tuple[str, ...]] = {}
    for stratum, groups in strata.items():
        for group in groups:
            if groups_seen.setdefault(group, stratum) != stratum:
                raise SplitIntegrityError(f"group {group} spans strata")
    out: dict[str, str] = {}
    for stratum in sorted(strata):
        groups = sorted(strata[stratum])
        # a reproducible shuffle, not a security decision; str seeds are hashed with SHA-512
        rng = random.Random(f"{seed}|{'|'.join(stratum)}")  # noqa: S311
        rng.shuffle(groups)
        n_dev = dev_groups(len(groups), dev_fraction)
        for k, group in enumerate(groups):
            for item_id in strata[stratum][group]:
                out[item_id] = "dev" if k < n_dev else "test"
    return out


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""


def split_record(
    assignments: Mapping[str, str],
    items: list[SplitItem],
    *,
    seed: int,
    dev_fraction: float,
    locked_dev: Mapping[str, list[str]],
    inputs: Mapping[str, Path],
    created_at: str,
    git_commit: str,
) -> dict:
    counts: dict[str, dict[str, int]] = {}
    for item in items:
        key = "/".join(item.stratum)
        counts.setdefault(key, {"dev": 0, "test": 0})[assignments[item.id]] += 1
    return {
        "version": 1,
        "seed": seed,
        "dev_fraction": dev_fraction,
        "created_at": created_at,
        "git_commit": git_commit,
        "inputs": {name: file_sha256(path) for name, path in sorted(inputs.items())},
        "assignments": dict(sorted(assignments.items())),
        "groups": {i.id: i.group for i in sorted(items, key=lambda i: i.id) if i.group != i.id},
        "strata": dict(sorted(counts.items())),
        "locked_dev": {suite: sorted(ids) for suite, ids in sorted(locked_dev.items())},
    }


def write_split(record: dict, path: Path, *, force: bool = False, reason: str = "",
                log: Path = SPLIT_LOG) -> Path:  # fmt: skip
    """Save a split. Immutable: an existing file is never replaced unless ``force``, which needs
    a reason and is logged (old and new SHA-256)."""
    for suite, ids in record["locked_dev"].items():
        check_split(suite, dict.fromkeys(ids, "dev"))
    if path.exists():
        if not force:
            raise SplitIntegrityError(f"{path.name} exists; splits are immutable")
        if not reason.strip():
            raise SplitIntegrityError("overwriting a split needs a reason")
    text = json.dumps(record, indent=1, sort_keys=True) + "\n"
    if path.exists():
        entry = {"at": record["created_at"], "file": path.name, "reason": reason,
                 "old_sha256": file_sha256(path),
                 "new_sha256": hashlib.sha256(text.encode()).hexdigest()}  # fmt: skip
        with log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))  # LF on every platform (the logged hash matches)
    return path


def load_split(path: Path) -> dict:
    record = json.loads(path.read_text(encoding="utf-8"))
    bad = {k: v for k, v in record["assignments"].items() if v not in SPLITS}
    if bad:
        raise SplitIntegrityError(f"{path.name}: unknown split values {bad}")
    for suite, ids in record["locked_dev"].items():
        check_split(suite, dict.fromkeys(ids, "dev"))
        overlap = set(ids) & set(record["assignments"])
        if overlap:
            raise SplitIntegrityError(f"{path.name}: locked items in the 20/80 split: {overlap}")
    return record
