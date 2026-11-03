"""scripts/lock_hashes.py must refuse to write a lock with incomplete or foreign hashes."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("lock_hashes", REPO_ROOT / "scripts/lock_hashes.py")
assert _spec and _spec.loader
lock_hashes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lock_hashes)

H1, H2, H3 = "a" * 64, "b" * 64, "c" * 64
SOURCE = """#
# pip-compile output
#
alpha==1.0
    # via -r requirements.in
beta-pkg==2.1
    # via alpha
"""


def _release(name: str, version: str, digests: list[str], host: str | None = None) -> dict:
    host = host or "https://files.pythonhosted.org/packages/xx/"
    return {
        "info": {"name": name, "version": version},
        "urls": [
            {"packagetype": "bdist_wheel", "url": f"{host}{name}-{i}.whl", "digests": {"sha256": d}}
            for i, d in enumerate(digests)
        ],
    }


def _fetcher(releases: dict[tuple[str, str], dict]):
    def fetch(name: str, version: str) -> dict:
        return releases[(name, version)]

    return fetch


GOOD = {
    ("alpha", "1.0"): _release("alpha", "1.0", [H2, H1]),
    ("beta-pkg", "2.1"): _release("beta_pkg", "2.1", [H3]),
}


def _run(tmp_path: Path, source: str, releases: dict) -> tuple[int, Path]:
    src, dst = tmp_path / "nohash.txt", tmp_path / "lock.txt"
    src.write_text(source, encoding="utf-8")
    return lock_hashes.main([str(src), str(dst)], fetch=_fetcher(releases)), dst


def test_writes_every_hash_from_pypi_json(tmp_path: Path) -> None:
    code, dst = _run(tmp_path, SOURCE, GOOD)
    assert code == 0
    found = lock_hashes.read_lock_hashes(dst.read_text(encoding="utf-8").splitlines())
    assert found == {("alpha", "1.0"): [H1, H2], ("beta-pkg", "2.1"): [H3]}


def test_fails_when_a_package_has_no_files(tmp_path: Path) -> None:
    releases = {**GOOD, ("beta-pkg", "2.1"): _release("beta-pkg", "2.1", [])}
    code, dst = _run(tmp_path, SOURCE, releases)
    assert code == 1 and not dst.exists()


@pytest.mark.parametrize(
    "bad_release",
    [
        _release("beta-pkg", "2.2", [H3]),  # JSON for a different version
        _release("other", "2.1", [H3]),  # JSON for a different project
        _release("beta-pkg", "2.1", [H3], host="https://mirror.invalid/"),  # not served by PyPI
        _release("beta-pkg", "2.1", ["not-a-sha256"]),  # malformed digest
    ],
)
def test_fails_on_hashes_not_from_exact_pypi_release(tmp_path: Path, bad_release: dict) -> None:
    code, dst = _run(tmp_path, SOURCE, {**GOOD, ("beta-pkg", "2.1"): bad_release})
    assert code == 1 and not dst.exists()


@pytest.mark.parametrize(
    "line",
    [
        "gamma>=1.0",
        "gamma @ https://example.com/gamma.whl",
        "-e ./local",
        f"    --hash=sha256:{H1}",  # a pre-existing hash that did not come from this script
    ],
)
def test_fails_on_source_lines_that_are_not_plain_pins(tmp_path: Path, line: str) -> None:
    code, dst = _run(tmp_path, SOURCE + line + "\n", GOOD)
    assert code == 1 and not dst.exists()


def test_verify_rejects_a_pin_without_hashes() -> None:
    lock = ["alpha==1.0 \\", f"    --hash=sha256:{H1}", "beta-pkg==2.1"]
    with pytest.raises(lock_hashes.LockError, match="no hash"):
        lock_hashes.verify_lock(lock, {("alpha", "1.0"): [H1], ("beta-pkg", "2.1"): [H3]})


def test_committed_lock_hashes_every_pin() -> None:
    lines = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    found = lock_hashes.read_lock_hashes(lines)
    source = lock_hashes.parse_pins(
        (REPO_ROOT / "requirements.nohash.txt").read_text(encoding="utf-8").splitlines()
    )
    assert set(found) == set(source)
    assert all(found.values()), [pin for pin, digests in found.items() if not digests]
