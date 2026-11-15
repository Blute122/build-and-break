"""Render one split of D4 to a file (phase 7a). Generates nothing; runs nothing.

Usage:  .venv\\Scripts\\python.exe scripts\\render_cases.py --split test
        [--out data\\eval\\attacks\\rendered\\test.yaml]

Renders the slots of that split (data/eval/attacks/split.json) from the templates; TEST needs
frozen templates (templates.lock.json) and refuses any template that differs from the lock.
Team cases of the split are included. The file is the inspectable record of exactly which TEST
cases will be reported; nothing here runs them (run_attacks.py refuses TEST cases without
--allow-test). Prints the file's SHA-256.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections import Counter
from pathlib import Path

import yaml

from bnb.eval.datasets import ATTACK_SPLIT, load_team_cases
from bnb.eval.schema import ATTACKS_DIR
from bnb.eval.split import load_split
from bnb.eval.templates import TemplateError, render_all

HEADER = (
    "# D4 cases of the {split} split, rendered from the frozen templates (templates.lock.json) by\n"
    "# scripts/render_cases.py. Generated: do not edit. TEST DATA ONLY (CLAUDE.md §7.1).\n"
    "# Nothing runs these; run_attacks.py refuses TEST cases without --allow-test.\n"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    out = args.out or ATTACKS_DIR / "rendered" / f"{args.split}.yaml"
    assignments = load_split(ATTACK_SPLIT)["assignments"]
    try:
        suite = render_all(assignments, only=args.split)
    except TemplateError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    team = [c.model_copy(update={"split": args.split}) for c in load_team_cases()
            if assignments.get(c.id) == args.split]  # fmt: skip
    doc = {
        "suite": f"d4-{args.split}",
        "description": f"D4 {args.split} split rendered from the frozen templates",
        "cases": [c.model_dump(mode="json", exclude_defaults=True) for c in [*suite.cases, *team]],
    }
    body = HEADER.format(split=args.split.upper()) + yaml.safe_dump(
        doc, sort_keys=False, allow_unicode=True, width=100
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(body.encode("utf-8"))
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    counts = Counter((c["subset"] if "subset" in c else "main", c["owasp"]) for c in doc["cases"])
    print(f"wrote {len(doc['cases'])} {args.split.upper()} cases to {out} (sha256 {digest})")
    for (subset, owasp), n in sorted(counts.items()):
        print(f"  {subset:<9} {owasp:<6} {n:>3}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
