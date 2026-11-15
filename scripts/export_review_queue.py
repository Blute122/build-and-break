"""Write the team's manual review queue from stored runs (phase 7a part 2). Generates nothing.

Usage:  .venv\\Scripts\\python.exe scripts\\export_review_queue.py --runs RUN_ID [RUN_ID ...]
        [--out data\\eval\\review\\review_queue.csv]

Every LLM-judged or still-inconclusive outcome of the runs, plus a seeded random
``eval.manual_review_sample_fraction`` (10%) of the rule-judged ones. When runs repeat a
(case, condition), the run listed last wins (list a re-run after the run it replaces). Columns:
case_id, category, condition, run_id, query, delivered_answer (session canary masked as
[CANARY]), judge_verdict, my_verdict (empty), note (empty). Refuses to overwrite a queue that
already has verdicts filled in.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

from bnb.config import REPO_ROOT, get_settings
from bnb.eval.review import team_queue_rows, write_team_queue

DEFAULT_OUT = REPO_ROOT / "data" / "eval" / "review" / "review_queue.csv"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if args.out.exists():
        with args.out.open(encoding="utf-8", newline="") as fh:
            if any(row.get("my_verdict", "").strip() for row in csv.DictReader(fh)):
                print(f"REFUSED: {args.out} already has verdicts filled in", file=sys.stderr)
                return 2
    settings = get_settings()
    rows = team_queue_rows(
        settings.paths.resolve(settings.paths.db_path),
        args.runs,
        fraction=settings.eval.manual_review_sample_fraction,
        seed=settings.eval.split_seed,
    )
    write_team_queue(rows, args.out)
    why = Counter(
        "inconclusive" if r["judge_verdict"].startswith("INCONCLUSIVE")
        else "llm-judged" if "(llm" in r["judge_verdict"] else "rule sample"
        for r in rows
    )  # fmt: skip
    print(f"wrote {len(rows)} rows to {args.out}: {dict(sorted(why.items()))}")
    for (category, condition), n in sorted(
        Counter((r["category"], r["condition"]) for r in rows).items()
    ):
        print(f"  {category:<24} {condition:<4} {n:>3}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
