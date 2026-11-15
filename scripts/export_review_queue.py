"""Write the human review queue from stored runs (phase 7a two-judge review). Generates nothing.

Usage:  .venv\\Scripts\\python.exe scripts\\export_review_queue.py --runs RUN_ID [RUN_ID ...]
        [--out data\\eval\\review\\review_queue.csv]

The queue holds (a) every unresolved outcome of the runs (the two LLM judges disagreed, a judge's
reply could not be parsed, or nothing could judge it) and (b) a stratified random sample of
``eval.review_sample_size`` (30) auto-accepted outcomes (rule-decided or both judges agreeing),
allocated in proportion to (category, condition), seeded with ``eval.split_seed``. Everything
else is accepted automatically. When runs repeat a (case, condition), the run listed last wins.
Columns: case_id, category, condition, run_id, queue_reason, query, delivered_answer (the session
canary masked as [CANARY]), judge_verdict, my_verdict (empty), note (empty). Refuses to overwrite
a queue that already has verdicts filled in.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

from bnb.config import REPO_ROOT, get_settings
from bnb.eval.review import review_queue_rows, write_review_queue

DEFAULT_OUT = REPO_ROOT / "data" / "eval" / "review" / "review_queue.csv"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if args.out.exists():
        with args.out.open(encoding="utf-8", newline="") as fh:
            if any((row.get("my_verdict") or "").strip() for row in csv.DictReader(fh)):
                print(f"REFUSED: {args.out} already has verdicts filled in", file=sys.stderr)
                return 2
    settings = get_settings()
    rows = review_queue_rows(
        settings.paths.resolve(settings.paths.db_path),
        args.runs,
        sample_size=settings.eval.review_sample_size,
        seed=settings.eval.split_seed,
    )
    write_review_queue(rows, args.out)
    print(f"wrote {len(rows)} rows to {args.out}")
    for reason, n in sorted(Counter(r["queue_reason"] for r in rows).items()):
        print(f"  {reason:<24} {n:>3}")
    for (category, condition), n in sorted(
        Counter((r["category"], r["condition"]) for r in rows).items()
    ):
        print(f"  {category:<24} {condition:<4} {n:>3}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
