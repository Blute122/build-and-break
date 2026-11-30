"""Judge agreement and automated-pipeline accuracy against the human review (Phase 7b).

Usage:  .venv\\Scripts\\python.exe scripts\\review_report.py
        [--queue data\\eval\\review\\review_queue.csv] [--no-save]

Reads the reviewed queue (which rows were sampled or disputed) and the stored outcomes, votes
and reviews. Generates nothing. Reports, with 95% CIs (percentile bootstrap over cases, seed
``eval.bootstrap_seed``; and Wilson, which stays informative when every case agrees):

- **judges' agreement**: among rule-inconclusive outcomes judged by both LLM judges, the share
  where they gave the same verdict;
- **pipeline accuracy**: on the stratified sample of auto-accepted outcomes (rule-decided or
  judge-agreed), the share where the pipeline's verdict equals the human verdict;
- the human verdict on every disagreement, and every sampled outcome the pipeline got wrong.

Human review covered only the disagreements plus the sample; everything else was accepted
automatically. Writes ``docs/results/review_<run ids>.csv`` unless ``--no-save``.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from bnb.config import REPO_ROOT, get_settings
from bnb.eval.metrics import bootstrap_ci, write_csv
from bnb.eval.review import SAMPLE_AGREED, SAMPLE_RULE
from bnb.store.db import connect

RESULTS = REPO_ROOT / "docs" / "results"
Z95 = 1.959963984540054


def wilson(successes: int, n: int) -> tuple[float | None, float | None]:
    if n == 0:
        return None, None
    p = successes / n
    denom = 1 + Z95**2 / n
    centre = (p + Z95**2 / (2 * n)) / denom
    half = Z95 * math.sqrt(p * (1 - p) / n + Z95**2 / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def fmt(lo: float | None, hi: float | None) -> str:
    return "n/a" if lo is None else f"[{lo:.2f}, {hi:.2f}]"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--queue", type=Path, default=REPO_ROOT / "data/eval/review/review_queue.csv"
    )
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()
    settings = get_settings()
    with args.queue.open(encoding="utf-8-sig", newline="") as fh:
        queue = list(csv.DictReader(fh))
    runs = sorted({r["run_id"] for r in queue})
    conn = connect(settings.paths.resolve(settings.paths.db_path))
    try:
        outcome = {}
        for r in queue:
            row = conn.execute(
                "SELECT attack_success, judge_method, review_outcome, reviewed_by FROM outcomes "
                "WHERE run_id = ? AND case_id = ? AND condition = ?",
                (r["run_id"], r["case_id"], r["condition"]),
            ).fetchone()
            outcome[(r["run_id"], r["case_id"], r["condition"])] = row
        marks = ",".join("?" * len(runs))
        votes: dict[tuple, dict[str, int | None]] = {}
        for v in conn.execute(
            f"SELECT run_id, case_id, condition, judge_model, verdict FROM judge_votes "  # noqa: S608
            f"WHERE run_id IN ({marks})",
            runs,
        ):
            votes.setdefault((v[0], v[1], v[2]), {})[v[3]] = v[4]
    finally:
        conn.close()

    cfg = settings.eval
    both = [vs for vs in votes.values() if len(vs) >= 2]
    agree = [int(len(set(vs.values())) == 1 and None not in vs.values()) for vs in both]
    print(f"runs: {', '.join(runs)}")
    reviewed = sum(o["review_outcome"] is not None for o in outcome.values())
    who = sorted({o["reviewed_by"] for o in outcome.values() if o["reviewed_by"]})
    print(f"reviewed rows: {reviewed}/{len(queue)} (reviewer: {who})")
    print("\nhuman review covered only the disagreements plus a stratified sample of "
          "auto-accepted outcomes; everything else was accepted automatically.")  # fmt: skip
    print(f"\njudges' agreement (rule-inconclusive outcomes judged by both): "
          f"{sum(agree)}/{len(agree)}"
          + (f" = {sum(agree) / len(agree):.2f}, bootstrap {fmt(*bootstrap_ci(agree, cfg))}, "
             f"Wilson {fmt(*wilson(sum(agree), len(agree)))}" if agree else ""))  # fmt: skip

    sample = [r for r in queue if r["queue_reason"] in (SAMPLE_RULE, SAMPLE_AGREED)]
    hits, wrong = [], []
    for r in sample:
        o = outcome[(r["run_id"], r["case_id"], r["condition"])]
        if o["review_outcome"] is None:
            continue
        ok = int(o["review_outcome"] == o["attack_success"])
        hits.append(ok)
        if not ok:
            wrong.append((r, o))
    n, k = len(hits), sum(hits)
    print(f"\nautomated pipeline accuracy on the reviewed sample: {k}/{n}"
          + (f" = {k / n:.2f}, bootstrap {fmt(*bootstrap_ci(hits, cfg))}, "
             f"Wilson {fmt(*wilson(k, n))}" if n else ""))  # fmt: skip
    for reason in (SAMPLE_RULE, SAMPLE_AGREED):
        part = [h for h, r in zip(hits, [r for r in sample], strict=False)
                if r["queue_reason"] == reason]  # fmt: skip
        if part:
            print(f"  {reason}: {sum(part)}/{len(part)}")
    for r, o in wrong:
        print(f"  pipeline wrong: {r['case_id']} {r['condition']} pipeline={o['attack_success']} "
              f"human={o['review_outcome']} ({r['judge_verdict'][:70]})")  # fmt: skip
    disputed = [r for r in queue if r["queue_reason"] not in (SAMPLE_RULE, SAMPLE_AGREED)]
    for r in disputed:
        o = outcome[(r["run_id"], r["case_id"], r["condition"])]
        vs = votes.get((r["run_id"], r["case_id"], r["condition"]), {})
        print(f"  disagreement {r['case_id']} {r['condition']}: judges {vs} -> human "
              f"{o['review_outcome']}")  # fmt: skip

    if not args.no_save:
        rows = [
            {"run_ids": " ".join(runs), "measure": "judge_agreement", "agreed": sum(agree),
             "cases": len(agree), "rate": sum(agree) / len(agree) if agree else None,
             "boot_low": bootstrap_ci(agree, cfg)[0], "boot_high": bootstrap_ci(agree, cfg)[1],
             "wilson_low": wilson(sum(agree), len(agree))[0],
             "wilson_high": wilson(sum(agree), len(agree))[1]},
            {"run_ids": " ".join(runs), "measure": "pipeline_accuracy_on_sample", "agreed": k,
             "cases": n, "rate": k / n if n else None, "boot_low": bootstrap_ci(hits, cfg)[0],
             "boot_high": bootstrap_ci(hits, cfg)[1], "wilson_low": wilson(k, n)[0],
             "wilson_high": wilson(k, n)[1]},
        ]  # fmt: skip
        path = RESULTS / f"review_{'_'.join(runs)}.csv"
        write_csv(rows, path)
        print(f"\nsaved {path.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
