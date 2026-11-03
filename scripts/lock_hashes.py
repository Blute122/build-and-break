"""Add --hash lines to a pip-compile lock file, using PyPI's per-version JSON API.

pip-tools 7.6.2 builds the wrong JSON API URL for https://pypi.org/simple (it requests
``/<name>/json`` instead of ``/pypi/<name>/json``), gets a 404, and falls back to downloading
every wheel for every platform to hash it. This script takes the resolved lock pip-compile
writes without ``--generate-hashes`` and adds the SHA-256 of every wheel and sdist PyPI
publishes for each pinned version: the same data ``--generate-hashes`` would record.
See docs/DECISIONS.md.

The script fails (exit 1) rather than write a weaker lock:
- the source may contain only ``name==version`` pins, comments and blank lines (no
  pre-existing hashes, URLs, editables or ranges), so every hash comes from this script;
- each hash must come from the PyPI JSON document for exactly that name and version;
- every pin in the written lock must carry at least one hash, and exactly the fetched set.

Usage:
    .venv\\Scripts\\pip-compile --unsafe-package torch --strip-extras \\
        --output-file requirements.nohash.txt requirements.in
    .venv\\Scripts\\python.exe scripts\\lock_hashes.py requirements.nohash.txt requirements.txt
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# stdlib only: this runs before requirements.txt is installed.
PYPI_JSON = "https://pypi.org/pypi/{name}/{version}/json"
PYPI_FILES_HOST = "https://files.pythonhosted.org/"
PIN = re.compile(r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)==(?P<version>[^\s;\\]+)\s*$")
HASH_LINE = re.compile(r"^\s+--hash=sha256:(?P<digest>[0-9a-f]{64})(?:\s*\\)?\s*$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")
HASHABLE = {"bdist_wheel", "sdist"}
CONTINUATION = " \\"
TIMEOUT_S = 60

Pin = tuple[str, str]
Fetcher = Callable[[str, str], dict]


class LockError(Exception):
    """The lock cannot be produced or verified with full hash coverage."""


def canonical(name: str) -> str:
    """PEP 503 normalised project name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_pins(lines: list[str]) -> list[Pin]:
    """Return the pins in a pip-compile output, rejecting anything that is not a plain pin."""
    pins: list[Pin] = []
    for number, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = PIN.match(line)
        if not match:
            raise LockError(f"line {number}: not a plain name==version pin: {stripped!r}")
        pins.append((match["name"], match["version"]))
    if not pins:
        raise LockError("source contains no pins")
    return pins


def fetch_pypi_json(name: str, version: str) -> dict:
    url = PYPI_JSON.format(name=name, version=version)
    with urllib.request.urlopen(url, timeout=TIMEOUT_S) as response:  # noqa: S310 (fixed https URL)
        return json.load(response)


def hashes_from_release(name: str, version: str, document: dict) -> list[str]:
    """Extract sha256 digests from the PyPI JSON for exactly ``name==version``."""
    info = document.get("info") or {}
    if canonical(str(info.get("name", ""))) != canonical(name):
        raise LockError(f"{name}=={version}: PyPI JSON is for project {info.get('name')!r}")
    if str(info.get("version", "")) != version:
        raise LockError(f"{name}=={version}: PyPI JSON is for version {info.get('version')!r}")
    digests: set[str] = set()
    for file_ in document.get("urls") or []:
        if file_.get("packagetype") not in HASHABLE:
            continue
        if not str(file_.get("url", "")).startswith(PYPI_FILES_HOST):
            raise LockError(f"{name}=={version}: file served from outside PyPI: {file_['url']}")
        digest = str((file_.get("digests") or {}).get("sha256", ""))
        if not SHA256.match(digest):
            raise LockError(f"{name}=={version}: missing or malformed sha256 for {file_['url']}")
        digests.add(digest)
    if not digests:
        raise LockError(f"{name}=={version}: PyPI lists no wheel or sdist files")
    return sorted(digests)


def add_hashes(lines: list[str], hashes: dict[Pin, list[str]]) -> list[str]:
    out: list[str] = []
    for line in lines:
        match = PIN.match(line)
        if not match:
            out.append(line)
            continue
        digests = hashes[(match["name"], match["version"])]
        out.append(line.rstrip() + CONTINUATION)
        out.extend(
            f"    --hash=sha256:{d}" + (CONTINUATION if i < len(digests) - 1 else "")
            for i, d in enumerate(digests)
        )
    return out


def read_lock_hashes(lines: list[str]) -> dict[Pin, list[str]]:
    """Map each pin in a hashed lock to the hashes listed under it."""
    found: dict[Pin, list[str]] = {}
    current: Pin | None = None
    for number, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            current = None if not line.startswith(" ") else current
            continue
        hash_match = HASH_LINE.match(line)
        if hash_match:
            if current is None:
                raise LockError(f"line {number}: hash without a preceding pin")
            found[current].append(hash_match["digest"])
            continue
        pin_match = PIN.match(stripped.removesuffix("\\").rstrip() if stripped else stripped)
        if not pin_match:
            raise LockError(f"line {number}: unexpected line in lock: {stripped!r}")
        current = (pin_match["name"], pin_match["version"])
        found[current] = []
    return found


def verify_lock(lines: list[str], expected: dict[Pin, list[str]]) -> None:
    """Every pin carries exactly the hashes fetched for it, and at least one."""
    found = read_lock_hashes(lines)
    if set(found) != set(expected):
        raise LockError(f"pins differ from source: {sorted(set(found) ^ set(expected))}")
    for pin, digests in found.items():
        if not digests:
            raise LockError(f"{pin[0]}=={pin[1]}: no hash in written lock")
        if sorted(digests) != sorted(expected[pin]):
            raise LockError(f"{pin[0]}=={pin[1]}: hashes differ from PyPI JSON")


def build_lock(source_lines: list[str], fetch: Fetcher = fetch_pypi_json) -> list[str]:
    pins = parse_pins(source_lines)

    def hashes_for(pin: Pin) -> list[str]:
        return hashes_from_release(*pin, fetch(*pin))

    with ThreadPoolExecutor(8) as pool:
        hashes = dict(zip(pins, pool.map(hashes_for, pins), strict=True))
    header = [
        "# Hashes added by scripts/lock_hashes.py from PyPI's per-version JSON API",
        "# (pip-tools 7.6.2 cannot fetch them; see docs/DECISIONS.md). Install with:",
        "#   .venv\\Scripts\\python.exe -m pip install --require-hashes -r requirements.txt",
        "# after installing torch from requirements-torch.txt.",
    ]
    lock = [*header, *add_hashes(source_lines, hashes)]
    verify_lock(lock, hashes)
    return lock


def main(argv: list[str] | None = None, fetch: Fetcher = fetch_pypi_json) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="pip-compile output without hashes")
    parser.add_argument("target", type=Path, help="lock file to write, with hashes")
    args = parser.parse_args(argv)

    try:
        lock = build_lock(args.source.read_text(encoding="utf-8").splitlines(), fetch)
    except LockError as exc:
        print(f"lock_hashes: FAILED: {exc}", file=sys.stderr)
        return 1
    with args.target.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lock) + "\n")
    pins = sum(1 for line in lock if PIN.match(line.removesuffix(CONTINUATION)))
    print(f"wrote {args.target}: {pins} pins, every one hashed from PyPI JSON", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
