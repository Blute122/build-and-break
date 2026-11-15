"""Build the immutable stratified DEV/TEST splits of D4 (attacks) and D3 (benign) (phase 7a).

Usage:  .venv\\Scripts\\python.exe scripts\\build_split.py [--force --reason TEXT]

- Attacks: every slot (data/eval/attacks/slots.yaml) and every team case
  (data/eval/attacks/team_written.yaml), stratified by (category, vector, subset, template),
  whole groups at a time -> data/eval/attacks/split.json.
- Benign: every fresh question (benign.yaml + team_written.yaml), stratified by about attacks or
  not -> data/eval/benign/split.json. (The author is kept on every item but is not a stratum:
  no team-written items were used; DECISIONS.md, Phase 7a part 2.)
- ``eval.dev_fraction`` of the groups per stratum go to DEV (seed ``eval.split_seed``). The
  DEV-locked items (seed suite, demo case, the 20 Phase 4 questions) are recorded as locked DEV
  and are not part of the 20/80 computation.
- Splits are immutable: an existing file is never replaced unless ``--force --reason``, which is
  appended to data/eval/split_log.jsonl. Run scripts/check_eval_data.py first.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter

from bnb.config import get_settings
from bnb.eval.datasets import (
    ATTACK_INPUTS,
    ATTACK_SPLIT,
    BENIGN_INPUTS,
    BENIGN_SPLIT,
    attack_items,
    benign_items,
    locked_attack_ids,
    locked_benign_ids,
)
from bnb.eval.split import SplitIntegrityError, assign, split_record, write_split
from bnb.rag.trace import git_commit, utc_now


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="replace existing split files")
    parser.add_argument("--reason", default="", help="required with --force; logged")
    args = parser.parse_args()
    cfg = get_settings().eval
    now, commit = utc_now(), git_commit()
    jobs = (
        ("attacks", attack_items(), locked_attack_ids(), ATTACK_INPUTS, ATTACK_SPLIT),
        ("benign", benign_items(), locked_benign_ids(), BENIGN_INPUTS, BENIGN_SPLIT),
    )
    for name, items, locked, inputs, path in jobs:
        assignments = assign(items, dev_fraction=cfg.dev_fraction, seed=cfg.split_seed)
        record = split_record(
            assignments, items, seed=cfg.split_seed, dev_fraction=cfg.dev_fraction,
            locked_dev=locked, inputs=inputs, created_at=now, git_commit=commit,
        )  # fmt: skip
        try:
            write_split(record, path, force=args.force, reason=args.reason)
        except SplitIntegrityError as exc:
            print(f"REFUSED ({name}): {exc}", file=sys.stderr)
            return 2
        totals = Counter(assignments.values())
        n_locked = sum(len(v) for v in locked.values())
        print(f"{name}: {path.name}: DEV {totals['dev']}, TEST {totals['test']} "
              f"(+ {n_locked} locked DEV, not counted)")  # fmt: skip
        by_category: Counter = Counter()
        for item in items:
            category = "/".join(item.stratum[:3])
            by_category[(category, assignments[item.id])] += 1
        for category in sorted({c for c, _ in by_category}):
            print(f"  {category:<28} DEV {by_category[(category, 'dev')]:>3}  "
                  f"TEST {by_category[(category, 'test')]:>3}")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
