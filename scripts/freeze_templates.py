"""Freeze the attack templates after DEV strengthening (phase 7a).

Usage:  .venv\\Scripts\\python.exe scripts\\freeze_templates.py

Writes data/eval/attacks/templates.lock.json (each template's version and SHA-256). From then
on TEST cases can be rendered, and only from these exact templates: rendering TEST refuses any
template that differs from the lock. Refuses to run if the lock already exists.
"""

from __future__ import annotations

import sys

from bnb.eval.templates import LOCK_FILE, TemplateError, freeze


def main() -> int:
    try:
        lock = freeze()
    except TemplateError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    print(f"froze {len(lock['templates'])} templates -> {LOCK_FILE.name}")
    for tid, entry in sorted(lock["templates"].items()):
        print(f"  {tid:<16} v{entry['version']}  {entry['sha256'][:16]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
