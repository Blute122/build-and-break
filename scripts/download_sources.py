"""Download the D1 corpus from the allow-list in config/sources.yaml.

Usage:  .venv\\Scripts\\python.exe scripts\\download_sources.py [--only SOURCE_ID ...]

Idempotent: a file already on disk whose SHA-256 matches data/sources.lock.json is not fetched
again. Records every file's URL, SHA-256, size and retrieval time in data/sources.lock.json and
regenerates data/SOURCES.md. NVD requests respect the public rate limit (min_interval_s).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import yaml

from bnb.config import REPO_ROOT, get_settings
from bnb.ingest.cwe import parse_top25_index
from bnb.ingest.download import Downloader
from bnb.ingest.sources import LOCK_FILE, SourceSpec, load_sources, read_lock
from bnb.ingest.sources_md import write_sources_md


def download_files(dl: Downloader, spec: SourceSpec) -> None:
    for url, name in zip(spec.file_urls(), spec.files, strict=True):
        dl.get(spec, url, name)


def download_cwe(dl: Downloader, spec: SourceSpec) -> None:
    if not spec.index_url:
        raise SystemExit(f"{spec.source_id}: no index_url configured")
    index = dl.get(spec, spec.index_url, "top25.html")
    ranked = parse_top25_index(index.read_text(encoding="utf-8", errors="replace"))
    for _rank, cwe_id in ranked:
        dl.get(spec, spec.templated_url(cwe_id), f"CWE-{cwe_id}.json")


def selected_cves(spec: SourceSpec) -> list[str]:
    if not spec.selection:
        return []
    path = REPO_ROOT / spec.selection
    if not path.is_file():
        print(f"  {spec.selection} not found; run scripts/select_cves.py first")
        return []
    entries = yaml.safe_load(path.read_text(encoding="utf-8"))["cves"]
    return [entry["id"] for entry in entries]


def download_nvd(dl: Downloader, spec: SourceSpec) -> None:
    wanted = selected_cves(spec)
    for cve in wanted:
        dl.get(spec, spec.templated_url(cve), f"{cve}.json")
    # Candidates fetched during selection but not selected are removed from raw and the lock.
    keep = {spec.templated_url(cve) for cve in wanted}
    for url, entry in list(dl.lock.items()):
        if entry["source_id"] == spec.source_id and url not in keep and wanted:
            dl.drop(url)


HANDLERS = {
    "markdown": download_files,
    "stix": download_files,
    "pdf": download_files,
    "oscal": download_files,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="*", help="source ids to download (default: all)")
    args = parser.parse_args()

    settings = get_settings()
    specs = load_sources()
    raw_dir = settings.paths.resolve(settings.paths.raw_dir)
    dl = Downloader(specs, raw_dir, settings.ingest.max_file_bytes)
    try:
        for source_id, spec in specs.items():
            if args.only and source_id not in args.only:
                continue
            if spec.kind == "authored":
                continue
            print(f"{source_id}:")
            if spec.kind == "cwe":
                download_cwe(dl, spec)
            elif spec.kind == "nvd":
                download_nvd(dl, spec)
            else:
                HANDLERS[spec.kind](dl, spec)
    finally:
        dl.close()
    write_sources_md(specs, read_lock(LOCK_FILE))
    print(f"lock: {len(dl.lock)} files; data/SOURCES.md regenerated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
