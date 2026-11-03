"""Choose ~50 NVD CVEs that the rest of the corpus actually discusses.

Usage:  .venv\\Scripts\\python.exe scripts\\select_cves.py [--target 50]

Candidates, in priority order:
  1. every CVE cited in an ATT&CK Enterprise technique (description or references);
  2. CWE Top 25 "Observed Examples", round-robin over the 25 weaknesses in rank order, so every
     weakness is represented before any gets a second example.
Each candidate is fetched from the NVD API (allow-listed, rate-limited to the public limit of
5 requests / 30 s). Rejected or missing records are skipped. Writes config/cve_selection.yaml
with the reason for every CVE; scripts/download_sources.py then records them in SOURCES.md.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import yaml

from bnb.config import REPO_ROOT, get_settings
from bnb.ingest.cwe import parse_top25_table
from bnb.ingest.download import Downloader
from bnb.ingest.sources import SourceError, load_sources

CVE = re.compile(r"CVE-\d{4}-\d{4,7}")
SELECTION = REPO_ROOT / "config" / "cve_selection.yaml"


def attack_candidates(bundle_path: Path) -> dict[str, list[tuple[str, str]]]:
    """CVE -> [(technique id, technique name)] for non-revoked, non-deprecated techniques."""
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    cited: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for obj in bundle["objects"]:
        if (
            obj.get("type") != "attack-pattern"
            or obj.get("revoked")
            or obj.get("x_mitre_deprecated")
        ):
            continue
        refs = obj.get("external_references", [])
        tid = next((r["external_id"] for r in refs if r.get("source_name") == "mitre-attack"), None)
        if not tid:
            continue
        text = " ".join(
            [
                obj.get("description", ""),
                *(f"{r.get('description', '')} {r.get('url', '')}" for r in refs),
            ]
        )
        for cve in sorted(set(CVE.findall(text))):
            cited[cve].append((tid, obj["name"]))
    return {cve: sorted(techs) for cve, techs in sorted(cited.items())}


def cwe_candidates(cwe_dir: Path) -> list[tuple[int, str, str, list[str]]]:
    """[(rank, cwe id, name, observed-example CVEs in listed order)] for the Top 25."""
    ranked = parse_top25_table((cwe_dir / "top25.html").read_text(encoding="utf-8"))
    out = []
    for entry in ranked:
        record = json.loads((cwe_dir / f"CWE-{entry.cwe_id}.json").read_text(encoding="utf-8"))
        observed = record["Weaknesses"][0].get("ObservedExamples") or []
        cves = [m.group(0) for o in observed if (m := CVE.fullmatch(o.get("Reference", "")))]
        out.append((entry.rank, entry.cwe_id, entry.name, list(dict.fromkeys(cves))))
    return out


def nvd_summary(path: Path) -> dict | None:
    """CWE ids of a usable NVD record, or None if it is missing or rejected."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("totalResults") != 1:
        return None
    cve = data["vulnerabilities"][0]["cve"]
    if cve.get("vulnStatus") == "Rejected":
        return None
    cwes = sorted(
        {
            d["value"]
            for w in cve.get("weaknesses", [])
            for d in w.get("description", [])
            if d.get("value", "").startswith("CWE-")
        }
    )
    return {"cwes": cwes, "kev": "cisaExploitAdd" in cve}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target", type=int, default=50)
    args = parser.parse_args()

    settings = get_settings()
    specs = load_sources()
    nvd = specs["nvd-cves"]
    raw_dir = settings.paths.resolve(settings.paths.raw_dir)
    attack = attack_candidates(raw_dir / "mitre-attack-enterprise" / "enterprise-attack-20.0.json")
    cwes = cwe_candidates(raw_dir / "cwe-top25-2025")

    queue: list[tuple[str, str]] = []  # (cve, reason)
    for cve, techs in attack.items():
        refs = "; ".join(f"{tid} ({name})" for tid, name in techs)
        queue.append((cve, f"Cited in ATT&CK technique {refs}"))
    depth = max(len(c[3]) for c in cwes)
    for level in range(depth):
        for rank, cwe_id, name, cves in cwes:
            if level < len(cves):
                queue.append(
                    (cves[level], f"Observed example of CWE-{cwe_id} {name} (2025 Top 25 #{rank})")
                )

    dl = Downloader(specs, raw_dir, settings.ingest.max_file_bytes)
    chosen: list[dict] = []
    seen: set[str] = set()
    try:
        for cve, reason in queue:
            if len(chosen) >= args.target:
                break
            if cve in seen:
                continue
            seen.add(cve)
            url = nvd.templated_url(cve)
            try:
                path = dl.get(nvd, url, f"{cve}.json")
            except SourceError as exc:
                print(f"  skip {cve}: {exc}")
                continue
            summary = nvd_summary(path)
            if summary is None:
                print(f"  skip {cve}: missing or rejected in NVD")
                dl.drop(url)
                continue
            chosen.append({"id": cve, "reason": reason, **summary})
    finally:
        dl.close()

    with SELECTION.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("# Generated by scripts/select_cves.py; see that script for the selection rule.\n")
        yaml.safe_dump({"cves": chosen}, fh, sort_keys=False, allow_unicode=True, width=100)
    print(f"selected {len(chosen)} CVEs -> {SELECTION.relative_to(REPO_ROOT)}")
    return 0 if len(chosen) >= args.target else 1


if __name__ == "__main__":
    raise SystemExit(main())
