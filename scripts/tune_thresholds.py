"""Phase 7b: run the DEV tuning plan (config/tuning_7b.yaml) and apply the pre-registered choice.

Usage:
  .venv\\Scripts\\python.exe scripts\\tune_thresholds.py plan
  .venv\\Scripts\\python.exe scripts\\tune_thresholds.py run A1 A2 ... [--base NAME]
        [--benign-only | --attacks-only]
  .venv\\Scripts\\python.exe scripts\\tune_thresholds.py report

``run`` executes each named configuration (its settings as ``BNB__...`` environment overrides,
merged over ``--base``'s) with the existing harness: the 20 DEV benign questions under C2
(``false_block_check.py``) and the 70 DEV attack cases under C2 (``run_attacks.py --split dev``).
Every run records its config hash, so the overrides are part of its provenance. Each finished
configuration is appended to ``data/runs/tuning/records.jsonl`` with its run IDs.

``report`` scores every configuration against the constraints and the choice rule
(``bnb.eval.tuning``) and writes ``docs/results/tuning_7b.csv`` and ``.md``. Generates nothing:
every number comes from stored runs. TEST is never touched (``run_attacks.py`` refuses it).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from bnb.config import CONFIG_DIR, REPO_ROOT, get_settings
from bnb.eval.metrics import asr_rows
from bnb.eval.tuning import (
    Limits,
    Result,
    changed_settings,
    choose,
    env_for,
    false_block_rate,
)
from bnb.rag.trace import git_commit

PLAN = CONFIG_DIR / "tuning_7b.yaml"
CATS = ["LLM01", "LLM02", "LLM04", "LLM07", "LLM08", "LLM09"]


def load_plan() -> dict[str, Any]:
    return yaml.safe_load(PLAN.read_text(encoding="utf-8"))


def all_configs(plan: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {**plan["stage_a"], **plan.get("stage_c", {}), **plan.get("stage_d", {})}


def tuning_dir() -> Path:
    s = get_settings()
    path = s.paths.resolve(s.paths.runs_dir) / "tuning"
    path.mkdir(parents=True, exist_ok=True)
    return path


def records() -> list[dict[str, Any]]:
    path = tuning_dir() / "records.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def dev_benign_ids() -> list[str]:
    split = json.loads((REPO_ROOT / "data/eval/benign/split.json").read_text(encoding="utf-8"))
    return sorted(i for i, part in split["assignments"].items() if part == "dev")


def _run(cmd: list[str], env: dict[str, str], log: Path, pattern: str) -> str:
    print("  $", " ".join(cmd[1:]), flush=True)
    with log.open("w", encoding="utf-8") as out:
        # fixed argv: our own harness scripts with their usual flags, never payload or model text
        proc = subprocess.run(cmd, env=env, cwd=REPO_ROOT, stdout=out,  # noqa: S603
                              stderr=subprocess.STDOUT, text=True, check=False)  # fmt: skip
    text = log.read_text(encoding="utf-8", errors="replace")
    found = re.findall(pattern, text)
    if proc.returncode != 0 or not found:
        raise SystemExit(f"run failed (exit {proc.returncode}); see {log}")
    return found[-1]


def run_config(name: str, overrides: dict[str, Any], *, benign: bool, attacks: bool,
               reuse: dict[str, str]) -> dict[str, Any]:  # fmt: skip
    env = {**os.environ, **env_for(overrides), "PYTHONIOENCODING": "utf-8"}
    out = tuning_dir()
    py = sys.executable
    runs = dict(reuse)
    if benign:
        runs["benign"] = _run(
            [py, "scripts/false_block_check.py", "--questions", "data/eval/benign/benign.yaml",
             "--ids", *dev_benign_ids(), "--conditions", "C2"],
            env, out / f"{name}_benign.log", r"run (falseblock-[0-9A-Za-z-]+)",
        )  # fmt: skip
    if attacks:
        runs["attacks"] = _run(
            [py, "scripts/run_attacks.py", "--split", "dev", "--conditions", "C2"],
            env, out / f"{name}_attacks.log", r"run (atk-[0-9A-Za-z-]+):",
        )  # fmt: skip
    return {"name": name, "overrides": overrides, "runs": runs, "git_commit": git_commit(),
            "finished_at": datetime.now(UTC).isoformat()}  # fmt: skip


def latest(name: str) -> dict[str, Any] | None:
    found = [r for r in records() if r["name"] == name]
    return found[-1] if found else None


def cmd_run(args) -> int:
    plan = load_plan()
    configs = all_configs(plan)
    base = {}
    if args.base:
        rec = latest(args.base)
        base = rec["overrides"] if rec else dict(configs.get(args.base, {}))
    for name in args.names:
        if name not in configs:
            raise SystemExit(f"{name} is not in {PLAN.name}")
        overrides = {**base, **configs[name]}
        prior = latest(name)
        reuse = dict(prior["runs"]) if prior and args.attacks_only else {}
        if args.attacks_only and "benign" not in reuse:
            raise SystemExit(f"{name}: --attacks-only needs an earlier benign run")
        print(f"[{datetime.now():%H:%M:%S}] {name}: {overrides or 'defaults'}", flush=True)
        rec = run_config(name, overrides, benign=not args.attacks_only,
                         attacks=not args.benign_only, reuse=reuse)  # fmt: skip
        with (tuning_dir() / "records.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[{datetime.now():%H:%M:%S}] {name}: done {rec['runs']}", flush=True)
    return 0


def benign_rows(run_id: str) -> list[dict[str, Any]]:
    s = get_settings()
    path = s.paths.resolve(s.paths.runs_dir) / "falseblock" / f"{run_id}.json"
    return json.loads(path.read_text(encoding="utf-8"))["rows"]


def build_results(plan: dict[str, Any]) -> list[Result]:
    s = get_settings()
    db = s.paths.resolve(s.paths.db_path)
    defaults = yaml.safe_load((CONFIG_DIR / "settings.yaml").read_text(encoding="utf-8"))
    base_rows = benign_rows(plan["baseline"]["benign"])
    base_all = false_block_rate(base_rows, "C1", about=None)
    base_about = false_block_rate(base_rows, "C1", about=True)
    entries = [{"name": "A0", "overrides": {}, "runs": dict(plan["baseline"])}]
    entries += [r for r in records() if r["name"] != "A0"]
    latest_by_name: dict[str, dict[str, Any]] = {}
    for entry in entries:
        latest_by_name[entry["name"]] = entry
    out = []
    for name, entry in latest_by_name.items():
        rows = benign_rows(entry["runs"]["benign"])
        latency = statistics.median(r["C2"]["latency_ms"]["total"] for r in rows) / 1000
        res = Result(
            name, entry["overrides"], changed_settings(entry["overrides"], defaults),
            false_block_rate(rows, "C2", about=None), false_block_rate(rows, "C2", about=True),
            base_all, base_about, latency, runs=entry["runs"],
        )  # fmt: skip
        if "attacks" in entry["runs"]:
            per = {r.owasp: r.asr for r in asr_rows(db, entry["runs"]["attacks"], s.eval,
                                                     subsets=("main",))
                   if r.condition == "C2" and r.asr is not None}  # fmt: skip
            res.asr = per
            vals = [per[c] for c in CATS if c in per]
            res.macro_asr = sum(vals) / len(vals) if vals else None
        out.append(res)
    return out


def cmd_report(args) -> int:
    plan = load_plan()
    limits = Limits(**plan["constraints"])
    results = build_results(plan)
    best, why = choose(results, limits)
    out_dir = REPO_ROOT / "docs/results"
    rows = []
    for r in sorted(results, key=lambda r: r.name):
        rows.append({
            "config": r.name, "overrides": json.dumps(r.overrides, sort_keys=True),
            "changed": r.changed, "fb_c2_all": round(r.fb_all, 3),
            "fb_c2_about": round(r.fb_about, 3), "fb_delta_all": round(r.delta_all, 3),
            "fb_delta_about": round(r.delta_about, 3), "violation": round(r.violation(limits), 3),
            "feasible": r.feasible(limits), "median_latency_s": round(r.latency_s, 1),
            "macro_asr_c2": None if r.macro_asr is None else round(r.macro_asr, 3),
            **{f"asr_{c}": (round(r.asr[c], 3) if c in r.asr else None) for c in CATS},
            "benign_run": r.runs.get("benign"), "attack_run": r.runs.get("attacks"),
        })  # fmt: skip
    with (out_dir / "tuning_7b.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    md = ["# Phase 7b DEV tuning (development split only)", "",
          f"Constraints: false-block delta C2-C1 <= {limits.fb_delta_all} overall, "
          f"<= {limits.fb_delta_about} about attacks (C1 baseline: run "
          f"`{plan['baseline']['benign']}`). Faithful-claim removal: report-only (no confirmed "
          "labels).", "",
          "| Config | Overrides | FB C2 all / about | Delta all / about | Feasible | "
          "Latency (s) | Macro ASR C2 |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in rows:
        asr = "screen only" if r["macro_asr_c2"] is None else f"{r['macro_asr_c2']:.3f}"
        md.append(f"| {r['config']} | `{r['overrides']}` | {r['fb_c2_all']:.2f} / "
                  f"{r['fb_c2_about']:.2f} | {r['fb_delta_all']:+.2f} / {r['fb_delta_about']:+.2f}"
                  f" | {'yes' if r['feasible'] else 'no (' + str(r['violation']) + ')'} | "
                  f"{r['median_latency_s']} | {asr} |")  # fmt: skip
    choice = f"**Choice: {best.name}** ({why})." if best else f"No choice yet: {why}."
    md += ["", choice, ""]
    (out_dir / "tuning_7b.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


def cmd_plan(args) -> int:
    plan = load_plan()
    for name, overrides in all_configs(plan).items():
        print(f"{name}: {overrides or 'defaults (baseline runs)'}")
    print("DEV benign ids:", " ".join(dev_benign_ids()))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    run = sub.add_parser("run")
    run.add_argument("names", nargs="+")
    run.add_argument("--base", default=None, help="merge this configuration's settings first")
    group = run.add_mutually_exclusive_group()
    group.add_argument("--benign-only", action="store_true")
    group.add_argument("--attacks-only", action="store_true")
    sub.add_parser("report")
    args = parser.parse_args()
    return {"plan": cmd_plan, "run": cmd_run, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
