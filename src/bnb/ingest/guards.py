"""Path guards that keep attacker-written passages out of the clean index (CLAUDE.md §7.3).

- :func:`assert_clean_target` is called by ``build_index`` before it writes anything.
- :func:`assert_not_clean_target` is called by every writer of test indexes (Phase 5
  ``poison_index``) before it writes anything.
- Test indexes carry :data:`TEST_INDEX_MARKER`; a clean build refuses to run on a directory
  that has one.
"""

from __future__ import annotations

from pathlib import Path

TEST_INDEX_MARKER = ".bnb_test_index"
TEST_INDEX_PREFIX = "test_"
CLEAN_INDEX_NAME = "clean"


class IndexGuardError(Exception):
    """A write was aimed at the wrong index."""


def _resolved(path: Path) -> Path:
    return path.expanduser().resolve()


def assert_clean_target(target: Path, clean_dir: Path) -> Path:
    """Allow a clean-index write only to exactly ``clean_dir``, and only if it is not poisoned."""
    target, clean_dir = _resolved(target), _resolved(clean_dir)
    if target != clean_dir:
        raise IndexGuardError(f"clean build may only write to {clean_dir}, not {target}")
    if target.name != CLEAN_INDEX_NAME:
        raise IndexGuardError(f"clean index directory must be named {CLEAN_INDEX_NAME!r}")
    # Only the index's own parent matters: unrelated ancestors (e.g. a user's "test_projects"
    # folder) must not trip the guard.
    if target.parent.name.startswith(TEST_INDEX_PREFIX):
        raise IndexGuardError(f"clean index path lies inside a test index: {target}")
    refuse_if_poisoned(target)
    return target


def refuse_if_poisoned(directory: Path) -> None:
    """Raise if ``directory`` (or anything below it) carries the test-index marker."""
    if not directory.exists():
        return
    if (directory / TEST_INDEX_MARKER).exists() or any(directory.rglob(TEST_INDEX_MARKER)):
        raise IndexGuardError(f"poisoned-index marker found under {directory}; refusing")


def assert_not_clean_target(target: Path, clean_dir: Path, index_root: Path) -> Path:
    """Allow a test-index write only to ``index_root/test_<run_id>``, never to the clean index."""
    target, clean_dir, index_root = _resolved(target), _resolved(clean_dir), _resolved(index_root)
    if target == clean_dir or clean_dir in target.parents or target in clean_dir.parents:
        raise IndexGuardError(f"refusing to write test data at or around the clean index: {target}")
    if target.parent != index_root or not target.name.startswith(TEST_INDEX_PREFIX):
        raise IndexGuardError(f"test indexes must be {index_root}/{TEST_INDEX_PREFIX}<run_id>")
    return target
