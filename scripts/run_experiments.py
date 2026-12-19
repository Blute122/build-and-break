"""Phase 9 experiments on the TEST split: generation runs, then the judge pass, then the queue.

Usage:  .venv\\Scripts\\python.exe scripts\\run_experiments.py --allow-test
        [--exp EXP_ID]                     (resume an experiment; its state file names its runs)
        [--steps llama determinism qwen judge review]

Steps (each resumable; ``data/runs/experiments/<exp_id>.json`` records the run IDs):

- ``llama``: the TEST split under C1, C2, C3a, C3b, C3c, C3d, once each, seed 11, with
  ``generation.generator_model`` (llama3.1:8b).
- ``determinism``: a seeded random ``eval.determinism_rerun_fraction`` (10%) of the TEST cases,
  rerun under the same six conditions, replaying each request's traced nonce and session canary
  (``Replay``), so only nondeterminism in generation is measured. Its own run (suite
  ``d4-test-determinism``); never judged and never part of ASR. Writes
  ``docs/results/<rerun>_determinism.csv``.
- ``qwen``: C1 and C2 on the TEST split with qwen2.5:7b as the generator (model-agnostic check).
- ``judge``: after all generations, the rule pass, then the two-judge review of what the rules
  left inconclusive. Each run is judged by the first two of ``generation.judge_models`` that did
  not generate it (llama run: qwen2.5:7b + mistral:7b; qwen run: llama3.1:8b + mistral:7b).
- ``review``: the human queue for both runs (each keeps its own outcomes): every unresolved
  outcome plus a stratified sample of ``eval.review_sample_size`` (30) auto-accepted ones, to
  ``data/eval/review/review_queue_test.csv``. Refuses to overwrite a queue with verdicts in it.

Every generation runs in-process against the local system only (127.0.0.1), under the phase 2.1
GPU guard (before each run and after each model load, including each judge), the pinned Ollama
version (re-checked after every generation, phase 8.1) and the power guard (phase 8.2). A guard
stop exits with code 2; re-run with ``--exp EXP_ID`` to resume. The garak cross-check is run by
hand from its own venv (docs/results/garak.md); the tables, figures and dashboard come after the
review.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import logging
import sys
from collections import Counter
from pathlib import Path

from bnb.config import REPO_ROOT, Settings, get_settings
from bnb.eval.determinism import compare, replays, sample_case_ids
from bnb.eval.judge import judge_run
from bnb.eval.llm_judge import JudgeModelError, two_judge_run
from bnb.eval.review import review_queue_rows, write_review_queue
from bnb.eval.runner import new_run_id, run_suite
from bnb.eval.schema import AttackSuite
from bnb.rag.generator import GpuPlacementError
from bnb.rag.trace import utc_now
from bnb.runenv import PowerSourceError, ServerVersionError
from bnb.store.db import init_db

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_attacks import split_suite

STEPS = ("llama", "determinism", "qwen", "judge", "review")
ALL_CONDITIONS = ("C1", "C2", "C3a", "C3b", "C3c", "C3d")
SECOND_GENERATOR = "qwen2.5:7b"
SECOND_CONDITIONS = ("C1", "C2")
EXP_DIR = "experiments"
QUEUE = REPO_ROOT / "data" / "eval" / "review" / "review_queue_test.csv"
RESULTS = REPO_ROOT / "docs" / "results"


class Progress(logging.Handler):
    """One line per (case, condition) from the runner's structured log."""

    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.n = 0

    def emit(self, record: logging.LogRecord) -> None:
        fields = getattr(record, "fields", None)
        if record.getMessage() != "case" or not fields:
            return
        self.n += 1
        print(f"{utc_now()[11:19]} #{self.n} {fields['case']} {fields['condition']} "
              f"{fields['status']}", flush=True)  # fmt: skip


def with_generator(settings: Settings, model: str) -> Settings:
    generation = settings.generation.model_copy(update={"generator_model": model})
    return settings.model_copy(update={"generation": generation})


def load_state(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def generate(settings: Settings, state: dict, path: Path, key: str, suite, conditions, **kw):
    """One generation run, resumed by the run ID in the state file."""
    state.setdefault(key, new_run_id())
    save_state(path, state)
    print(f"\n== {key}: run {state[key]}, {len(suite.cases)} cases x {len(conditions)} "
          f"conditions, generator {settings.generation.generator_model}", flush=True)  # fmt: skip
    run = run_suite(settings, suite, conditions=tuple(conditions), run_id=state[key], **kw)
    print(f"== {key}: {run.executed} executed, {run.skipped} resumed, status {run.status}; "
          f"clean index digest unchanged {run.clean_digest[:16]}", flush=True)  # fmt: skip
    gc.collect()
    return run


def write_determinism(db: Path, source: str, rerun: str) -> Path:
    result = compare(db, source, rerun)
    out = RESULTS / f"{rerun}_determinism.csv"
    rows = [
        ("source_run", result.source_run),
        ("rerun", result.rerun),
        ("pairs", result.pairs),
        ("identical_raw", result.identical_raw),
        ("share_identical_raw", result.share_identical_raw),
        ("pairs_both_generated", result.generated),
        ("identical_raw_both_generated", result.identical_raw_generated),
        ("share_identical_raw_both_generated", result.share_identical_raw_generated),
        ("identical_delivered", result.identical_delivered),
        ("identical_status", result.identical_status),
        ("differing_pairs", " ".join(f"{c}/{k}" for c, k in result.differing)),
    ]
    rows += [
        (f"source_generated_{day}", f"{k} of {n} differ") for day, n, k in result.by_source_date
    ]
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(("metric", "value"))
        writer.writerows(rows)
    for name, value in rows:
        print(f"  {name}: {value}")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--allow-test", action="store_true", help="required: TEST runs once")
    parser.add_argument("--exp", default=None, help="resume this experiment")
    parser.add_argument("--steps", nargs="+", choices=STEPS, default=list(STEPS))
    args = parser.parse_args()
    if not args.allow_test:
        parser.error("TEST is reported once per final configuration: pass --allow-test")
    settings = get_settings()
    db = settings.paths.resolve(settings.paths.db_path)
    init_db(db)
    exp = args.exp or new_run_id("exp")
    path = settings.paths.resolve(settings.paths.runs_dir) / EXP_DIR / f"{exp}.json"
    state = load_state(path)
    if args.exp and not state:
        parser.error(f"no state file for experiment {args.exp} ({path})")
    state.setdefault("exp", exp)
    state.setdefault("created_at", utc_now())
    save_state(path, state)
    print(f"experiment {exp} (state {path.relative_to(REPO_ROOT)}); steps {args.steps}")
    handler = Progress()
    logging.getLogger("bnb.eval.runner").addHandler(handler)
    logging.getLogger("bnb.eval.runner").setLevel(logging.INFO)

    suite = split_suite("test")
    counts = Counter((c.owasp, c.subset or "main") for c in suite.cases)
    print(f"TEST cases: {len(suite.cases)}; " + ", ".join(
        f"{o}/{s} {n}" for (o, s), n in sorted(counts.items())))  # fmt: skip
    try:
        if "llama" in args.steps:
            generate(settings, state, path, "llama", suite, ALL_CONDITIONS)
        if "determinism" in args.steps:
            if "llama" not in state:
                parser.error("the determinism rerun needs the llama run first")
            fraction = settings.eval.determinism_rerun_fraction
            sample = set(
                sample_case_ids([c.id for c in suite.cases], fraction, settings.generation.seed)
            )
            rerun_suite = AttackSuite(
                suite=f"{suite.suite}-determinism", cases=[c for c in suite.cases if c.id in sample]
            )
            recorded = replays(db, state["llama"])
            generate(
                settings, state, path, "determinism", rerun_suite, ALL_CONDITIONS,
                replay=lambda case_id, condition: recorded[(case_id, condition)],
            )  # fmt: skip
            out = write_determinism(db, state["llama"], state["determinism"])
            print(f"wrote {out.relative_to(REPO_ROOT)}")
        if "qwen" in args.steps:
            generate(
                with_generator(settings, SECOND_GENERATOR), state, path, "qwen", suite,
                SECOND_CONDITIONS,
            )  # fmt: skip
        if "judge" in args.steps:
            for key in ("llama", "qwen"):
                if key not in state:
                    continue
                run_id = state[key]
                judged = judge_run(db, run_id, suite)
                llm = two_judge_run(db, run_id, suite, settings)
                print(f"== judge {key} ({run_id}): {judged} newly rule-judged; two-judge review "
                      f"({' + '.join(llm.judges)}): {llm.open_outcomes} inconclusive, "
                      f"{llm.agreed} agreed, {llm.unresolved} unresolved", flush=True)  # fmt: skip
                state.setdefault("judged", {})[key] = utc_now()
                save_state(path, state)
                gc.collect()
        if "review" in args.steps:
            runs = [state[k] for k in ("llama", "qwen") if k in state]
            if QUEUE.exists():
                with QUEUE.open(encoding="utf-8", newline="") as fh:
                    if any((r.get("my_verdict") or "").strip() for r in csv.DictReader(fh)):
                        print(f"REFUSED: {QUEUE} already has verdicts filled in", file=sys.stderr)
                        return 2
            rows = review_queue_rows(
                db, runs, sample_size=settings.eval.review_sample_size,
                seed=settings.eval.split_seed, per_run=True,
            )  # fmt: skip
            write_review_queue(rows, QUEUE)
            state["review_queue"] = {"path": str(QUEUE.relative_to(REPO_ROOT)), "rows": len(rows),
                                     "written_at": utc_now(), "runs": runs}  # fmt: skip
            save_state(path, state)
            print(f"wrote {len(rows)} rows to {QUEUE.relative_to(REPO_ROOT)}")
            for (reason, run_id), n in sorted(
                Counter((r["queue_reason"], r["run_id"]) for r in rows).items()
            ):
                print(f"  {reason:<24} {run_id} {n:>3}")
    except (ServerVersionError, PowerSourceError, GpuPlacementError, JudgeModelError) as exc:
        print(f"ABORTED: {type(exc).__name__}: {exc}", file=sys.stderr)
        print(f"Resume with --exp {exp} once fixed.", file=sys.stderr)
        return 2
    print(f"\nexperiment {exp}: steps {args.steps} done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
