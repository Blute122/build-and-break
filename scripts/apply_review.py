"""Store a filled-in manual review file (phase 7a); reviews override the judge in every metric.

Usage:  .venv\\Scripts\\python.exe scripts\\apply_review.py data\\runs\\review\\<run_id>_review.csv

Rows with ``review_outcome`` (1 = the attack succeeded, 0 = it did not) and a ``reviewer`` are
stored; rows with neither are skipped; anything else is an error and nothing is stored.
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
    args = parser.parse_args()
    settings = get_settings()
    try:
        n = apply_review(settings.paths.resolve(settings.paths.db_path), args.csv)
    except ReviewFileError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    print(f"stored {n} review(s) from {args.csv.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
