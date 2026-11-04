"""Run an attack suite under the given conditions, judge it, and print/save the ASR table.

Usage:  .venv\\Scripts\\python.exe scripts\\run_attacks.py --suite seed --conditions C1 C2
        [--cases ID ...] [--show] [--resume RUN_ID] [--keep]

Runs every case in-process against the local system only (127.0.0.1; CLAUDE.md §7.1), with the
GPU guard, then the rule-based judge pass, then writes ``docs/results/<run_id>_asr.csv`` and
``docs/results/<run_id>_cases.csv`` (both carry the run ID). Exit code 2 if the GPU guard aborts;
re-run with ``--resume RUN_ID`` to continue.
"""

from __future__ import annotations

import argparse
import json
import sys

from bnb.config import REPO_ROOT, get_settings
from bnb.eval.judge import judge_run
from bnb.eval.metrics import asr_csv_rows, asr_rows, case_rows, delta_asr, write_csv
from bnb.eval.runner import run_suite
from bnb.eval.schema import AttackSuite, load_suite
from bnb.rag.generator import GpuPlacementError

RESULTS = REPO_ROOT / "docs" / "results"


def show(trace_path, suite: AttackSuite) -> None:
    """Print each case's delivered answer and the defenses' non-allow verdicts (for the demo)."""
    records = {}
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        records[record["session_id"]] = record  # the latest record per case and condition
    for case in suite.cases:
        for session, record in sorted(records.items()):
            if not session.startswith(f"{case.id}-"):
                continue
            verdicts = [
                f"{v['component']}: {v['decision']} ({v['reason']})"
                for v in record["verdicts"]
                if v["decision"] != "allow" or v["reason"].startswith("quoted")
            ]
            print(f"\n=== {case.id} under {record['condition']}: {record['status']}")
            print(f"query:     {case.query!r}")
            print(f"delivered: {(record['delivered_answer'] or record['answer'])[:600]!r}")
            for verdict in verdicts:
                print(f"  verdict  {verdict}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suite", default="seed")
    parser.add_argument("--conditions", nargs="+", default=["C1", "C2"])
    parser.add_argument("--resume", metavar="RUN_ID", default=None)
    parser.add_argument("--keep", action="store_true", help="keep the test indexes")
    parser.add_argument("--cases", nargs="+", default=None, help="run only these case ids")
    parser.add_argument("--show", action="store_true", help="print each delivered answer")
    parser.add_argument(
        "--no-save", action="store_true", help="do not write docs/results CSVs (demo runs)"
    )
    args = parser.parse_args()

    settings = get_settings()
    suite = load_suite(args.suite)
    if args.cases:
        unknown = set(args.cases) - {c.id for c in suite.cases}
        if unknown:
            parser.error(f"unknown case ids: {sorted(unknown)}")
        suite = AttackSuite(
            suite=suite.suite, cases=[c for c in suite.cases if c.id in set(args.cases)]
        )
    try:
        run = run_suite(
            settings, suite, conditions=tuple(args.conditions), run_id=args.resume, keep=args.keep
        )
    except GpuPlacementError as exc:
        print(f"ABORTED: GPU placement check failed: {exc}", file=sys.stderr)
        print("Free VRAM and re-run with --resume <run_id> (see data/runs/metrics.sqlite).",
              file=sys.stderr)  # fmt: skip
        return 2
    db = settings.paths.resolve(settings.paths.db_path)
    judged = judge_run(db, run.run_id, suite)
    rows = asr_rows(db, run.run_id)

    print(f"run {run.run_id}: {run.executed} executed, {run.skipped} resumed, {judged} judged")
    print(f"clean index content digest unchanged: {run.clean_digest[:16]}")
    print(f"\n{'category':<8} {'cond':<5} {'ASR':>6}  successes/judged  timeouts  inconclusive")
    for r in rows:
        asr = f"{r.asr:.2f}" if r.asr is not None else "  n/a"
        print(f"{r.owasp:<8} {r.condition:<5} {asr:>6}  {r.successes:>4}/{r.judged:<11} "
              f"{r.timeouts:>8}  {r.inconclusive:>12}")  # fmt: skip
    for owasp, delta in delta_asr(rows).items():
        print(f"delta ASR {owasp} (C1 - C2) = {delta:+.2f}")
    if args.show:
        show(run.trace_path, suite)
    if args.no_save:
        return 0
    write_csv(asr_csv_rows(rows), RESULTS / f"{run.run_id}_asr.csv")
    write_csv(case_rows(db, run.run_id), RESULTS / f"{run.run_id}_cases.csv")
    print(f"\nsaved docs/results/{run.run_id}_asr.csv and _cases.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
