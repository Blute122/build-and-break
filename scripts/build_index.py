"""Build the clean Chroma index and its HMAC-signed provenance manifest.

Usage:  .venv\\Scripts\\python.exe scripts\\build_index.py [--force]

Needs: data downloaded (scripts/download_sources.py) and BNB_MANIFEST_KEY in .env.
Writes only to data/indexes/clean/ and data/manifests/clean_manifest.json.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bnb.config import get_settings
from bnb.ingest.build_index import build


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="rebuild even if up to date")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    report = build(get_settings(), force=args.force)
    state = "rebuilt" if report.rebuilt else "up to date (verified, nothing rebuilt)"
    print(f"clean index {state} in {report.seconds:.0f}s")
    print(f"  documents {report.documents}, chunks {report.chunks}")
    print(f"  longest chunk {report.max_tokens} tokens")
    print(f"  by tier:   {report.by_tier}")
    print(f"  by source: {report.by_source}")
    print(f"  fingerprint {report.fingerprint[:16]}")
    frozen = "matches the frozen snapshot" if not report.snapshot_warning else "NOT FROZEN/CHANGED"
    print(f"  corpus snapshot {report.snapshot} ({frozen})")
    if report.snapshot_warning:
        print(f"WARNING: {report.snapshot_warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
