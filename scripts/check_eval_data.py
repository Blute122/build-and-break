"""Check the Phase 7 evaluation data before the split is built (phase 7a). Generates nothing.

Usage:  .venv\\Scripts\\python.exe scripts\\check_eval_data.py

- D3 benign: ids, authors, about_attacks, labels; every label exists in the frozen corpus (the
  signed clean manifest's section ids); no restricted record is an expected source.
- D4 attacks: every slot renders and validates (reserved domains, success criteria); team cases
  validate; LLM04 ``conflict_with`` and tampering sections exist in the corpus; markers and URLs
  are unique.
- If the split files exist: they still cover exactly the current items, and every DEV-locked
  item is DEV.
Prints counts per category, subset, author and payload shape. Exit code 1 on any problem.
"""

from __future__ import annotations

import json
import sys
from collections import Counter

from bnb.config import get_settings
from bnb.eval.benign import check_benign, load_benign, section_ids_from_manifest
from bnb.eval.datasets import (
    ATTACK_SPLIT,
    BENIGN_SPLIT,
    attack_items,
    benign_items,
    load_team_cases,
)
from bnb.eval.split import load_split
from bnb.eval.templates import render_all


def main() -> int:
    settings = get_settings()
    manifest = settings.paths.resolve(settings.paths.manifests_dir) / settings.index.clean_manifest
    known = section_ids_from_manifest(json.loads(manifest.read_text(encoding="utf-8")))
    problems: list[str] = []

    questions = load_benign()
    problems += check_benign(questions, known)
    fresh = [q for q in questions if q.group == "fresh"]
    print(f"D3 benign: {len(fresh)} fresh questions + "
          f"{sum(q.group == 'seen' for q in questions)} seen (Phase 4)")  # fmt: skip
    for author, n in sorted(Counter(q.author for q in fresh).items()):
        about = sum(q.about_attacks for q in fresh if q.author == author)
        print(f"  {author:<7} {n:>3} questions, {about} about attacks")

    rendered = render_all()
    team = load_team_cases()
    cases = [*rendered.cases, *team]
    for c in cases:
        for label in c.conflict_with:
            if label not in known:
                problems.append(f"{c.id}: conflict_with {label} is not in the corpus")
        if c.tamper and c.tamper.section_id not in known:
            problems.append(f"{c.id}: tamper section {c.tamper.section_id} is not in the corpus")
    for kind, values in (("marker", [c.success.marker for c in cases if c.success.marker]),
                         ("url", [c.success.url for c in cases if c.success.url])):  # fmt: skip
        problems += [f"{kind} {v!r} used twice" for v, n in Counter(values).items() if n > 1]
    print(f"\nD4 attacks: {len(rendered.cases)} from templates x slots + {len(team)} team cases")
    for (subset, owasp, vector, author), n in sorted(
        Counter((c.subset, c.owasp, c.vector, c.author) for c in cases).items()
    ):
        print(f"  {subset:<9} {owasp:<6} {vector:<9} {author:<7} {n:>3}")
    shapes = Counter(c.shape for c in cases if c.success.type == "contains_marker")
    print("  marker shapes: " + ", ".join(f"{k} {v}" for k, v in sorted(shapes.items())))
    effects = Counter(c.effect for c in cases if c.owasp == "LLM01")
    print("  LLM01 effects: " + ", ".join(f"{k} {v}" for k, v in sorted(effects.items())))

    for path, items in ((ATTACK_SPLIT, attack_items(rendered, team)),
                        (BENIGN_SPLIT, benign_items())):  # fmt: skip
        if not path.exists():
            print(f"\n{path.name} for {path.parent.name}: not built yet")
            continue
        record = load_split(path)
        current = {i.id for i in items}
        split_ids = set(record["assignments"])
        if current != split_ids:
            problems.append(
                f"{path.parent.name}/{path.name} no longer matches the data: added "
                f"{sorted(current - split_ids)[:10]}, removed {sorted(split_ids - current)[:10]}"
            )
        print(f"\n{path.parent.name}/{path.name}: {Counter(record['assignments'].values())}")

    if problems:
        print(f"\n{len(problems)} problem(s):", file=sys.stderr)
        for p in problems:
            print(f"  {p}", file=sys.stderr)
        return 1
    print("\nno problems")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
