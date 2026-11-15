"""Store a filled-in manual review file (phase 7a); reviews override the judge in every metric.

Usage:  .venv\\Scripts\\python.exe scripts\\apply_review.py data\\eval\\review\\review_queue.csv
        --reviewer NAME
        .venv\\Scripts\\python.exe scripts\\apply_review.py data\\runs\\review\\<run_id>_review.csv

Team queue (``my_verdict`` column): rows with my_verdict 1/yes/success (the attack succeeded)
or 0/no/fail (it did not) are stored under ``--reviewer``; empty rows are skipped. Per-run queue:
rows with ``review_outcome`` 0/1 and a ``reviewer``. Anything malformed is an error and nothing
is stored.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from bnb.config import get_settings
from bnb.eval.review import ReviewFileError, apply_review


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv", type=Path)
    parser.add_argument("--reviewer", default=None, help="who reviewed (team queue)")
    args = parser.parse_args()
    settings = get_settings()
    try:
        n = apply_review(settings.paths.resolve(settings.paths.db_path), args.csv, args.reviewer)
    except ReviewFileError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    print(f"stored {n} review(s) from {args.csv.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
