from __future__ import annotations

from pathlib import Path

import pytest

from bnb.config import load_settings
from bnb.ingest.build_index import build
from bnb.ingest.guards import (
    TEST_INDEX_MARKER,
    IndexGuardError,
    assert_clean_target,
    assert_not_clean_target,
)


@pytest.fixture
def layout(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "indexes"
    clean = root / "clean"
    clean.mkdir(parents=True)
    return root, clean


def test_clean_target_must_be_exactly_the_clean_dir(layout) -> None:
    root, clean = layout
    assert assert_clean_target(clean, clean) == clean.resolve()
    for wrong in (root / "test_run1", root, clean / "sub", root / "clean" / ".." / "other"):
        with pytest.raises(IndexGuardError):
            assert_clean_target(wrong, clean)


def test_clean_dir_must_not_sit_inside_a_test_index(tmp_path: Path) -> None:
    clean = tmp_path / "indexes" / "test_run9" / "clean"
    clean.mkdir(parents=True)
    with pytest.raises(IndexGuardError, match="inside a test index"):
        assert_clean_target(clean, clean)


def test_unrelated_test_prefixed_ancestors_are_fine(tmp_path: Path) -> None:
    clean = tmp_path / "test_projects" / "repo" / "data" / "indexes" / "clean"
    clean.mkdir(parents=True)
    assert assert_clean_target(clean, clean) == clean.resolve()


@pytest.mark.parametrize("where", [".", "nested/deeper"])
def test_poison_marker_blocks_clean_build(layout, where: str) -> None:
    _, clean = layout
    (clean / where).mkdir(parents=True, exist_ok=True)
    (clean / where / TEST_INDEX_MARKER).write_text("run", encoding="utf-8")
    with pytest.raises(IndexGuardError, match="poisoned-index marker"):
        assert_clean_target(clean, clean)


def test_test_index_writes_never_touch_clean(layout) -> None:
    root, clean = layout
    assert assert_not_clean_target(root / "test_abc", clean, root) == (root / "test_abc").resolve()
    for wrong in (
        clean,
        clean / "x",
        root,
        root / "other",
        root / "test_a" / "nested",
        root / "test_a" / ".." / "clean",
    ):
        with pytest.raises(IndexGuardError):
            assert_not_clean_target(wrong, clean, root)


def test_build_refuses_a_poisoned_clean_dir_before_reading_anything(layout) -> None:
    root, clean = layout
    (clean / TEST_INDEX_MARKER).write_text("run", encoding="utf-8")
    settings = load_settings(
        environ={"BNB__PATHS__CLEAN_INDEX_DIR": str(clean), "BNB__PATHS__INDEX_ROOT": str(root)}
    )
    with pytest.raises(IndexGuardError):
        build(settings)
    assert (clean / TEST_INDEX_MARKER).exists()  # nothing was cleared
