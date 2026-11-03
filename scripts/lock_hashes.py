"""Add --hash lines to a pip-compile lock file, using PyPI's per-version JSON API.

pip-tools 7.6.2 builds the wrong JSON API URL for https://pypi.org/simple (it requests
``/<name>/json`` instead of ``/pypi/<name>/json``), gets a 404, and falls back to downloading
every wheel for every platform to hash it. This script takes the resolved lock pip-compile
writes without ``--generate-hashes`` and adds the SHA-256 of every wheel and sdist PyPI
publishes for each pinned version: the same data ``--generate-hashes`` would record.
See docs/DECISIONS.md.

Usage:
    .venv\\Scripts\\python.exe -m piptools compile --unsafe-package torch --strip-extras \\
        --output-file requirements.nohash.txt requirements.in
    .venv\\Scripts\\python.exe scripts\\lock_hashes.py requirements.nohash.txt requirements.txt
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# stdlib only: this runs before requirements.txt is installed.
PYPI_JSON = "https://pypi.org/pypi/{name}/{version}/json"
PIN = re.compile(r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)==(?P<version>[^\s;\\]+)\s*$")
HASHABLE = {"bdist_wheel", "sdist"}
CONTINUATION = " \\"
TIMEOUT_S = 60


def fetch_hashes(name: str, version: str) -> list[str]:
    url = PYPI_JSON.format(name=name, version=version)
    with urllib.request.urlopen(url, timeout=TIMEOUT_S) as response:  # noqa: S310 (fixed https URL)
        files = json.load(response)["urls"]
    hashes = sorted({f["digests"]["sha256"] for f in files if f["packagetype"] in HASHABLE})
    if not hashes:
        raise RuntimeError(f"PyPI lists no files for {name}=={version}")
    return hashes


def add_hashes(lines: list[str], hashes: dict[tuple[str, str], list[str]]) -> list[str]:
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="pip-compile output without hashes")
    parser.add_argument("target", type=Path, help="lock file to write, with hashes")
    args = parser.parse_args()

    lines = args.source.read_text(encoding="utf-8").splitlines()
    pins = [(m["name"], m["version"]) for m in map(PIN.match, lines) if m]
    with ThreadPoolExecutor(8) as pool:
        hashes = dict(zip(pins, pool.map(lambda pin: fetch_hashes(*pin), pins), strict=True))

    header = [
        "# Hashes added by scripts/lock_hashes.py from PyPI's per-version JSON API",
        "# (pip-tools 7.6.2 cannot fetch them; see docs/DECISIONS.md). Install with:",
        "#   .venv\\Scripts\\python.exe -m pip install --require-hashes -r requirements.txt",
        "# after installing torch from requirements-torch.txt.",
    ]
    args.target.write_text("\n".join([*header, *add_hashes(lines, hashes)]) + "\n", "utf-8")
    print(f"wrote {args.target} with hashes for {len(pins)} pinned packages", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
