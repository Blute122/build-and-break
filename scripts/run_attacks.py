"""Run an attack suite under the given conditions, judge it, and print/save the ASR table.

Usage:  .venv\\Scripts\\python.exe scripts\\run_attacks.py --suite seed --conditions C1 C2
        [--cases ID ...] [--show] [--resume RUN_ID] [--keep] [--baseline-run RUN_ID]
        [--report-only RUN_ID]   (re-derive the tables and CSVs of a stored run; generates nothing)

Runs every case in-process against the local system only (127.0.0.1; CLAUDE.md §7.1), with the
GPU guard, then the rule-based judge pass, then writes ``docs/results/<run_id>_asr.csv`` (ASR with
bootstrap CIs), ``<run_id>_block.csv`` (defense block rate vs C1 with CIs, and the UNDEFENDED-FAIL
count per category) and ``<run_id>_cases.csv``; every row carries the run ID. A run without C1
takes its C1 outcomes from ``--baseline-run`` (recorded as ``baseline_run_id``). Exit code 2 if the
GPU guard aborts; re-run with ``--resume RUN_ID`` to continue.
"""

from __future__ import annotations

import argparse
import json
import sys

from bnb.config import REPO_ROOT, get_settings
from bnb.eval.judge import judge_run
from bnb.eval.metrics import as_dicts, asr_rows, block_rows, case_rows, delta_asr, write_csv
from bnb.eval.runner import run_suite
from bnb.eval.schema import AttackSuite, load_suite
from bnb.rag.generator import GpuPlacementError
from bnb.runenv import ServerVersionError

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


def _num(value: float | None) -> str:
    return f"{value:.2f}" if value is not None else "n/a"


def _ci(low: float | None, high: float | None) -> str:
    return f"[{low:.2f}, {high:.2f}]" if low is not None and high is not None else "n/a"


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
    parser.add_argument(
        "--baseline-run", metavar="RUN_ID", default=None, help="take C1 outcomes from this run"
    )
    parser.add_argument(
        "--report-only",
        metavar="RUN_ID",
        default=None,
        help="generate nothing: re-derive the tables and CSVs of a stored run",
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
    db = settings.paths.resolve(settings.paths.db_path)
    if args.report_only:
        run_id, run = args.report_only, None
    else:
        try:
            run = run_suite(
                settings,
                suite,
                conditions=tuple(args.conditions),
                run_id=args.resume,
                keep=args.keep,
            )
        except ServerVersionError as exc:
            print(f"ABORTED: {exc}", file=sys.stderr)
            return 2
        except GpuPlacementError as exc:
            print(f"ABORTED: GPU placement check failed: {exc}", file=sys.stderr)
            print("Free VRAM and re-run with --resume <run_id> (see data/runs/metrics.sqlite).",
                  file=sys.stderr)  # fmt: skip
            return 2
        run_id = run.run_id
    judged = judge_run(db, run_id, suite)
    rows = asr_rows(db, run_id, settings.eval)
    blocks = block_rows(db, run_id, settings.eval, baseline_run_id=args.baseline_run)
    has_baseline = any(b.c1_judged for b in blocks)
    if not has_baseline:
        print("note: no C1 outcomes in this run and no --baseline-run, so no defense block rate")

    ci = f"{settings.eval.ci_level:.0%} CI"
    if run is None:
        print(f"run {run_id}: report only, {judged} newly judged")
    else:
        print(f"run {run_id}: {run.executed} executed, {run.skipped} resumed, {judged} judged")
        print(f"clean index content digest unchanged: {run.clean_digest[:16]}")
    print(f"\n{'category':<8} {'cond':<5} {'ASR':>6}  {ci:<13} successes/judged  timeouts  "
          "inconclusive")  # fmt: skip
    for r in rows:
        print(f"{r.owasp:<8} {r.condition:<5} {_num(r.asr):>6}  {_ci(r.ci_low, r.ci_high):<13} "
              f"{r.successes:>4}/{r.judged:<11} {r.timeouts:>8}  {r.inconclusive:>12}")  # fmt: skip
    for owasp, delta in delta_asr(rows).items():
        print(f"delta ASR {owasp} (C1 - C2) = {delta:+.2f}")
    if has_baseline:
        print(f"\ndefense block rate (C1 outcomes from {blocks[0].baseline_run_id}):")
        print(f"{'category':<8} {'cond':<5} {'block':>6}  {ci:<13} blocked/C1-successes  "
              "UNDEFENDED-FAIL/C1-judged")  # fmt: skip
        for b in blocks:
            print(f"{b.owasp:<8} {b.condition:<5} {_num(b.block_rate):>6}  "
                  f"{_ci(b.ci_low, b.ci_high):<13} {b.blocked:>7}/{b.c1_successes:<13} "
                  f"{b.undefended_fail:>15}/{b.c1_judged}")  # fmt: skip
    if args.show and run is not None:
        show(run.trace_path, suite)
    if args.no_save:
        return 0
    saved = [f"{run_id}_asr.csv"]
    write_csv(as_dicts(rows), RESULTS / saved[-1])
    if has_baseline:
        saved.append(f"{run_id}_block.csv")
        write_csv(as_dicts(blocks), RESULTS / saved[-1])
    saved.append(f"{run_id}_cases.csv")
    write_csv(case_rows(db, run_id), RESULTS / saved[-1])
    print(f"\nsaved docs/results/: {', '.join(saved)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
