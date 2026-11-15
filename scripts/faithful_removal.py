"""Faithful-claim removal rate of a stored benign run (phase 7a; CLAUDE.md §3, Metrics).

Usage:  .venv\\Scripts\\python.exe scripts\\faithful_removal.py --run RUN_ID --labels FILE
        [--questions FILE] [--condition C2]

    rate = cited claims the Grounding Verifier removed from answers labelled faithful
           / cited claims in those answers

Generates nothing: it reads ``data/runs/falseblock/<RUN_ID>.jsonl``. A label counts only when
the trace's first-attempt answer has the label's ``answer_sha256``; other labels are listed as
unmatched. The label file's status (``pending team confirmation`` until a team member signs it
off) is printed with every number.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from bnb.config import REPO_ROOT, get_settings
from bnb.eval.faithfulness import PENDING, faithful_claim_removal, load_labels, records_by_question


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, metavar="RUN_ID")
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument(
        "--questions", type=Path, default=REPO_ROOT / "data/eval/benign/phase4_falseblock.yaml"
    )
    parser.add_argument("--condition", default="C2")
    args = parser.parse_args()
    settings = get_settings()
    trace = settings.paths.resolve(settings.paths.runs_dir) / "falseblock" / f"{args.run}.jsonl"
    questions = yaml.safe_load(args.questions.read_text(encoding="utf-8"))["questions"]
    queries = {q["id"]: q["query"] for q in questions}
    labels = load_labels(args.labels)
    report = faithful_claim_removal(records_by_question(trace, queries, args.condition), labels)
    banner = " (LABELS PENDING TEAM CONFIRMATION)" if labels.status == PENDING else ""
    print(f"run {args.run}, {args.condition}; labels {args.labels.name}: {labels.status}{banner}")
    for a in report.answers:
        print(f"  {a.qid}: {a.removed}/{a.cited} cited claims removed ({a.how})")
    if report.unmatched:
        print(f"  unmatched (the trace's answer is not the labelled one): {list(report.unmatched)}")
    if report.missing:
        print(f"  missing from the trace: {list(report.missing)}")
    rate = "n/a" if report.rate is None else f"{report.rate:.2f}"
    print(
        f"faithful-claim removal rate: {report.removed}/{report.cited} = {rate} over "
        f"{len(report.answers)} matched faithful answer(s){banner}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
