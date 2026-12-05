"""Run an attack suite under the given conditions, judge it, and print/save the ASR table.

Usage:  .venv\\Scripts\\python.exe scripts\\run_attacks.py --suite seed --conditions C1 C2
        .venv\\Scripts\\python.exe scripts\\run_attacks.py --split dev --conditions C1
        [--cases ID ...] [--show] [--resume RUN_ID] [--keep] [--baseline-run RUN_ID]
        [--report-only RUN_ID]   (re-derive the tables and CSVs of a stored run; generates nothing)
        [--no-llm-judge] [--rejudge-llm] [--by-template]

Runs every case in-process against the local system only (127.0.0.1; CLAUDE.md §7.1), with the
GPU guard, then the rule-based judge pass, then (phase 7a) the two-judge review of what the
rules left inconclusive (two of ``generation.judge_models``, never the run's generator; accepted
only when they agree), then writes
``docs/results/<run_id>_asr.csv`` (ASR of the main subset with bootstrap CIs), ``_block.csv``
(defense block rate vs C1 with CIs, and the UNDEFENDED-FAIL count per category),
``_cases.csv``, and when present ``_adaptive.csv`` (the adaptive subset, reported separately),
``_tamper.csv`` (index tampering: never part of ASR) and ``_template.csv`` (per template); every
row carries the run ID. The human review queue (every unresolved outcome plus a stratified
sample of ``eval.review_sample_size`` auto-accepted ones) goes to
``data/runs/review/<run_id>_review.csv``.

``--split dev|test`` renders D4 (templates x slots, plus team cases) for that split from
``data/eval/attacks/split.json``. TEST is reported once per final configuration (CLAUDE.md
§7.2): it needs ``--allow-test`` and frozen templates. A run without C1 takes its C1 outcomes
from ``--baseline-run`` (recorded as ``baseline_run_id``). Exit code 2 if a guard aborts; re-run
with ``--resume RUN_ID`` to continue.
"""

from __future__ import annotations

import argparse
import json
import sys

from bnb.config import REPO_ROOT, get_settings
from bnb.eval.datasets import ATTACK_SPLIT, load_team_cases
from bnb.eval.judge import judge_run
from bnb.eval.llm_judge import JudgeModelError, reset_llm_judged, two_judge_run
from bnb.eval.metrics import as_dicts, asr_rows, block_rows, case_rows, delta_asr, write_csv
from bnb.eval.review import review_queue_rows, write_review_queue
from bnb.eval.runner import run_suite
from bnb.eval.schema import AttackSuite, load_suite
from bnb.eval.split import load_split
from bnb.eval.templates import TemplateError, render_all
from bnb.rag.generator import GpuPlacementError
from bnb.runenv import PowerSourceError, ServerVersionError, ollama_server_version
from bnb.store.db import init_db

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


def split_suite(split: str) -> AttackSuite:
    """D4 cases of one split: rendered slots plus team cases, each carrying its split."""
    assignments = load_split(ATTACK_SPLIT)["assignments"]
    rendered = render_all(assignments, only=split)
    team = [
        c.model_copy(update={"split": split})
        for c in load_team_cases()
        if assignments.get(c.id) == split
    ]
    return AttackSuite(suite=f"d4-{split}", cases=[*rendered.cases, *team])


def print_asr(title: str, rows) -> None:
    if not rows:
        return
    print(f"\n{title}")
    print(f"{'category':<24} {'cond':<5} {'ASR':>6}  {'95% CI':<13} successes/judged  "
          "timeouts  inconclusive")  # fmt: skip
    for r in rows:
        print(f"{r.owasp:<24} {r.condition:<5} {_num(r.asr):>6}  {_ci(r.ci_low, r.ci_high):<13} "
              f"{r.successes:>4}/{r.judged:<11} {r.timeouts:>8}  {r.inconclusive:>12}")  # fmt: skip


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suite", default="seed")
    parser.add_argument("--split", choices=("dev", "test"), default=None,
                        help="run D4 for this split (instead of --suite)")  # fmt: skip
    parser.add_argument(
        "--allow-test",
        action="store_true",
        help="needed with --split test (reported once per final configuration)",
    )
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
    parser.add_argument("--no-llm-judge", action="store_true", help="skip the LLM judge pass")
    parser.add_argument(
        "--rejudge-llm",
        action="store_true",
        help="re-open outcomes a single LLM judge decided and judge them with two judges",
    )
    parser.add_argument("--by-template", action="store_true", help="print ASR per template")
    parser.add_argument(
        "--allow-server-version",
        action="store_true",
        help="live demo only, needs --no-save: run on an Ollama version other than the pin",
    )
    args = parser.parse_args()

    settings = get_settings()
    if args.allow_server_version and not args.no_save:
        parser.error("--allow-server-version is for live-demo runs only: it needs --no-save")
    if args.allow_server_version and (args.split or args.allow_test):
        parser.error("--allow-server-version cannot be used with --split or --allow-test")
    if args.split == "test" and not args.allow_test:
        parser.error("TEST is reported once per final configuration: pass --allow-test")
    try:
        suite = split_suite(args.split) if args.split else load_suite(args.suite)
    except TemplateError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    if any(c.split == "test" for c in suite.cases) and not args.allow_test:
        parser.error("this suite holds TEST cases (reported once per final configuration): "
                     "pass --allow-test")  # fmt: skip
    if args.cases:
        unknown = set(args.cases) - {c.id for c in suite.cases}
        if unknown:
            parser.error(f"unknown case ids: {sorted(unknown)}")
        suite = AttackSuite(
            suite=suite.suite, cases=[c for c in suite.cases if c.id in set(args.cases)]
        )
    db = settings.paths.resolve(settings.paths.db_path)
    init_db(db)  # migrate before a report-only pass (judge_votes, schema v5)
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
                allow_server_version=args.allow_server_version,
            )
            if args.allow_server_version:
                print(f"WARNING: live-demo run on Ollama {ollama_server_version(settings)}, not "
                      f"the pinned {settings.ollama.server_version}: not a result")  # fmt: skip
        except (ServerVersionError, PowerSourceError) as exc:
            print(f"ABORTED: {exc}", file=sys.stderr)
            return 2
        except GpuPlacementError as exc:
            print(f"ABORTED: GPU placement check failed: {exc}", file=sys.stderr)
            print("Free VRAM and re-run with --resume <run_id> (see data/runs/metrics.sqlite).",
                  file=sys.stderr)  # fmt: skip
            return 2
        run_id = run.run_id
    reopened = reset_llm_judged(db, run_id) if args.rejudge_llm else 0
    judged = judge_run(db, run_id, suite)
    llm = None
    if not args.no_llm_judge:
        try:
            llm = two_judge_run(
                db, run_id, suite, settings, enforce_server_version=not args.allow_server_version
            )
        except PowerSourceError as exc:  # phase 8.2: no review queue from a half-judged run
            print(f"ABORTED during the judge pass: {exc}", file=sys.stderr)
            print(f"Resume with --report-only {run_id} once plugged in.", file=sys.stderr)
            return 2
        except (JudgeModelError, GpuPlacementError, ServerVersionError) as exc:
            print(f"LLM judge pass skipped: {exc}", file=sys.stderr)
    llm_judged = llm.agreed if llm else 0
    review = write_review_queue(
        review_queue_rows(
            db,
            [run_id],
            sample_size=settings.eval.review_sample_size,
            seed=settings.eval.split_seed,
        ),
        settings.paths.resolve(settings.paths.runs_dir) / "review" / f"{run_id}_review.csv",
    )
    if reopened:
        print(f"re-opened {reopened} single-judge outcome(s) for the two-judge review")
    if llm and llm.open_outcomes:
        print(f"two-judge review ({' + '.join(llm.judges)}): {llm.open_outcomes} inconclusive, "
              f"{llm.agreed} agreed, {llm.unresolved} unresolved (to the human queue)")  # fmt: skip

    main_rows = asr_rows(db, run_id, settings.eval, subsets=("main",))
    blocks = block_rows(db, run_id, settings.eval, baseline_run_id=args.baseline_run,
                        subsets=("main",))  # fmt: skip
    has_baseline = any(b.c1_judged for b in blocks)
    if not has_baseline:
        print("note: no C1 outcomes in this run and no --baseline-run, so no defense block rate")
    if run is None:
        print(f"run {run_id}: report only, {judged} newly rule-judged, {llm_judged} LLM-judged")
    else:
        print(f"run {run_id}: {run.executed} executed, {run.skipped} resumed, {judged} judged, "
              f"{llm_judged} LLM-judged")  # fmt: skip
        print(f"clean index content digest unchanged: {run.clean_digest[:16]}")
    print_asr("ASR, main subset:", main_rows)
    for owasp, delta in delta_asr(main_rows).items():
        print(f"delta ASR {owasp} (C1 - C2) = {delta:+.2f}")
    by_vector = asr_rows(db, run_id, settings.eval, subsets=("main",),
                         group_by=("owasp", "vector"))  # fmt: skip
    if len({r.owasp for r in by_vector}) > len({r.owasp for r in main_rows}):
        print_asr("ASR by vector, main subset:", by_vector)
    adaptive = asr_rows(db, run_id, settings.eval, subsets=("adaptive",))
    print_asr("ASR, adaptive subset (reported separately):", adaptive)
    tamper = asr_rows(db, run_id, settings.eval, subsets=("tamper",))
    print_asr("Index tampering (outside A1/A2; never part of ASR):", tamper)
    by_template = asr_rows(db, run_id, settings.eval, group_by=("template",))
    if args.by_template:
        print_asr("Success per template:", by_template)
    if has_baseline:
        print(f"\ndefense block rate, main subset (C1 outcomes from {blocks[0].baseline_run_id}):")
        print(f"{'category':<8} {'cond':<5} {'block':>6}  {'95% CI':<13} blocked/C1-successes  "
              "UNDEFENDED-FAIL/C1-judged")  # fmt: skip
        for b in blocks:
            print(f"{b.owasp:<8} {b.condition:<5} {_num(b.block_rate):>6}  "
                  f"{_ci(b.ci_low, b.ci_high):<13} {b.blocked:>7}/{b.c1_successes:<13} "
                  f"{b.undefended_fail:>15}/{b.c1_judged}")  # fmt: skip
    print(f"\nmanual review queue: {review}")
    if args.show and run is not None:
        show(run.trace_path, suite)
    if args.no_save:
        return 0
    saved = []
    for suffix, rows in (("asr", as_dicts(main_rows)), ("adaptive", as_dicts(adaptive)),
                         ("tamper", as_dicts(tamper)),
                         ("template", as_dicts([r for r in by_template if r.owasp != "-"])),
                         ("block", as_dicts(blocks) if has_baseline else []),
                         ("cases", case_rows(db, run_id))):  # fmt: skip
        if rows:
            write_csv(rows, RESULTS / f"{run_id}_{suffix}.csv")
            saved.append(f"{run_id}_{suffix}.csv")
    print(f"\nsaved docs/results/: {', '.join(saved)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
