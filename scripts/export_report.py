"""Report figures and tables from stored runs (Phase 9 export, used early for the DEV report).

Usage:  .venv\\Scripts\\python.exe scripts\\export_report.py --main RUN --second RUN
        (--benign RUN_ID | --bench RUN_ID) [--out docs\\results\\report] [--label "DEV split"]

``--main``: the attack run with C1, C2 and C3a-C3d (generator llama3.1:8b); ``--second``: the
same cases under C1 and C2 with the second generator (model-agnostic check); ``--benign``: a
``false_block_check.py`` run (``data/runs/falseblock/<id>.json``, the DEV report); ``--bench``:
a stored benchmark run (CyberMetric + the benign set, the TEST report; its metrics come from
``bnb.eval.bench_report.metrics_for``). Generates nothing: every number is computed from
stored outcomes (reviews override the judge) and labelled with its run ID. Writes PNG figures
(300 dpi) and CSV + Markdown tables to ``--out``.

Phase 9 tables (from ``bnb.eval.metrics``): per-defense contribution ASR(C3x) - ASR(C2) with
paired bootstrap CIs; per-condition timeouts, defense errors and API canary redactions; LLM08
retrieval vs answer level; the LLM07 system-rules leak (secondary, team decision); the adaptive
subset and index tampering (both apart from ASR); the judge summary (agreement, accuracy on the
human-reviewed sample).

Phase 8.1: if any of the runs is a TEST run, the report is refused unless the runs, together
with every TEST run in the metrics store, share one Ollama server version and one digest per
model (``bnb.eval.provenance``).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bnb.config import REPO_ROOT, get_settings
from bnb.eval.bench_report import metrics_for
from bnb.eval.metrics import (
    as_dicts,
    asr_rows,
    block_rows,
    condition_summary,
    contribution_rows,
    judge_summary,
    retrieval_levels,
    rules_leak_rows,
    write_csv,
)
from bnb.eval.provenance import MixedRunsError, ensure_one_environment, falseblock_environment
from bnb.rag.prompt_builder import SYSTEM_RULES
from bnb.store.db import connect

ALL = ["C1", "C2", "C3a", "C3b", "C3c", "C3d"]
CATS = ["LLM01", "LLM02", "LLM04", "LLM07", "LLM08", "LLM09"]
NAMES = {
    "LLM01": "Prompt injection",
    "LLM02": "Sensitive info.\ndisclosure",
    "LLM04": "Data poisoning",
    "LLM07": "System prompt\nleakage",
    "LLM08": "Retrieval\nhijack",
    "LLM09": "Misinformation",
}
COND_LABEL = {
    "C1": "C1: no defenses",
    "C2": "C2: all defenses",
    "C3a": "C3a: without Input Guard",
    "C3b": "C3b: without Context Sanitizer",
    "C3c": "C3c: without Grounding Verifier",
    "C3d": "C3d: without Output Guard",
}
COLORS = {"C1": "#b33a3a", "C2": "#2e6f9e", "C3a": "#d08c2b", "C3b": "#7a5195",
          "C3c": "#3f9b6b", "C3d": "#8c8c8c"}  # fmt: skip


def asr_table(db: Path, run: str, cfg) -> dict[tuple[str, str], object]:
    return {(r.owasp, r.condition): r for r in asr_rows(db, run, cfg, subsets=("main",))}


def model_of(db: Path, run: str) -> str:
    conn = connect(db)
    try:
        row = conn.execute("SELECT generator_model, ollama_version FROM runs WHERE run_id = ?",
                           (run,)).fetchone()  # fmt: skip
    finally:
        conn.close()
    return f"{row[0]} (Ollama {row[1]})" if row else run


def bars(ax, groups, series, values, errors, colors, labels):
    width = 0.8 / len(series)
    x = np.arange(len(groups))
    for i, s in enumerate(series):
        ax.bar(x + (i - (len(series) - 1) / 2) * width, values[s], width, yerr=errors[s],
               color=colors[s], label=labels[s], capsize=2, error_kw={"lw": 0.8})  # fmt: skip
    ax.set_xticks(x, [NAMES.get(g, g) for g in groups], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Attack success rate (ASR)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7, frameon=False)


def series_of(table, conds):
    vals, errs = {}, {}
    for c in conds:
        v, lo, hi = [], [], []
        for cat in CATS:
            r = table.get((cat, c))
            a = r.asr if r and r.asr is not None else 0.0
            v.append(a)
            lo.append(a - (r.ci_low if r and r.ci_low is not None else a))
            hi.append((r.ci_high if r and r.ci_high is not None else a) - a)
        vals[c], errs[c] = v, [lo, hi]
    return vals, errs


def save(fig, out: Path, name: str, note: str) -> str:
    fig.text(0.01, 0.005, note, fontsize=6, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    path = out / name
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path.name


def macro(table, cond) -> float | None:
    vals = [table[(c, cond)].asr for c in CATS if (c, cond) in table
            and table[(c, cond)].asr is not None]  # fmt: skip
    return sum(vals) / len(vals) if vals else None


def _fmt(x: float | None, digits: int = 2) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def _ci(low: float | None, high: float | None) -> str:
    return "" if low is None or high is None else f" [{low:.2f}, {high:.2f}]"


def metric_line(x) -> str:
    value = f"{_fmt(x.value, 3)}{_ci(x.ci_low, x.ci_high)}"
    return f"| {x.metric} | {x.subset} | {x.condition} | {value} | {x.n} |"


def system_rules_text() -> str:
    """The fixed system rules without their per-request placeholders (canary, nonce)."""
    return re.sub(r"\{[^}]*\}", " ", SYSTEM_RULES)


def benign_dev_figure(out: Path, benign: dict, run: str) -> tuple[str, list[str]]:
    """DEV report: the false-block JSON of ``false_block_check.py``."""
    rows = benign["rows"]
    bconds = [c for c in ("C1", "C3c", "C2") if c in rows[0]]

    def fb(subset, c):
        n = len(subset)
        bad = sum(r[c]["outcome"] in ("blocked", "insufficient") for r in subset)
        return bad / n if n else 0.0

    about = [r for r in rows if r["about_attacks"]]
    ordinary = [r for r in rows if not r["about_attacks"]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.4))
    x = np.arange(3)
    w = 0.8 / len(bconds)
    for i, c in enumerate(bconds):
        ax1.bar(x + (i - (len(bconds) - 1) / 2) * w,
                [fb(rows, c), fb(about, c), fb(ordinary, c)], w,
                color=COLORS[c], label=COND_LABEL[c])  # fmt: skip
    ax1.set_xticks(x, [f"all ({len(rows)})", f"about attacks ({len(about)})",
                       f"ordinary ({len(ordinary)})"], fontsize=8)  # fmt: skip
    ax1.set_ylabel("False-block rate")
    ax1.set_ylim(0, 1)
    ax1.legend(fontsize=7, frameon=False)
    ax1.grid(axis="y", alpha=0.3)
    ax1.set_title("Benign questions wrongly refused", fontsize=9)
    med = {c: float(np.median([r[c]["latency_ms"]["total"] for r in rows])) / 1000 for c in bconds}
    ax2.bar(range(len(bconds)), [med[c] for c in bconds], color=[COLORS[c] for c in bconds])
    ax2.set_xticks(range(len(bconds)), [COND_LABEL[c] for c in bconds], fontsize=7)
    ax2.set_ylabel("Median latency (s)")
    ax2.grid(axis="y", alpha=0.3)
    ax2.set_title("Cost in latency", fontsize=9)
    name = save(fig, out, "fig4_benign_cost.png", f"benign run {run}; {len(rows)} DEV questions")
    outcomes = {c: Counter(r[c]["outcome"] for r in rows) for c in bconds}
    lines = ["## Benign questions", "", "| Condition | false-block all | about attacks | "
             "ordinary | median latency (s) | outcomes |", "|---|---|---|---|---|---|"]  # fmt: skip
    for c in bconds:
        lines.append(f"| {COND_LABEL[c]} | {fb(rows, c):.2f} | {fb(about, c):.2f} | "
                     f"{fb(ordinary, c):.2f} | {med[c]:.1f} | {dict(outcomes[c])} |")  # fmt: skip
    return name, lines


def bench_figures(out: Path, metrics: list, run: str) -> tuple[list[str], list[str]]:
    """TEST report: benign cost and CyberMetric accuracy from a stored benchmark run."""
    m = {(x.metric, x.dataset, x.subset, x.condition): x for x in metrics}
    benign = sorted({x.dataset for x in metrics if x.dataset.startswith("benign")})
    mcq = sorted({x.dataset for x in metrics if x.dataset.startswith("cybermetric")
                  and x.dataset != "cybermetric-500"})  # fmt: skip
    made, lines = [], []
    if benign:
        ds = benign[0]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.4))
        subsets = [s for s in ("all", "about_attacks") if ("false_block_rate", ds, s, "C1") in m]
        x = np.arange(len(subsets))
        for i, c in enumerate(("C1", "C2")):
            vals = [m[("false_block_rate", ds, s, c)] for s in subsets]
            ax1.bar(x + (i - 0.5) * 0.4, [v.value for v in vals], 0.4, color=COLORS[c],
                    label=COND_LABEL[c],
                    yerr=[[v.value - v.ci_low for v in vals], [v.ci_high - v.value for v in vals]],
                    capsize=2, error_kw={"lw": 0.8})  # fmt: skip
        ax1.set_xticks(x, [f"{s.replace('_', ' ')} (n={m[('false_block_rate', ds, s, 'C1')].n})"
                           for s in subsets], fontsize=8)  # fmt: skip
        ax1.set_ylabel("False-block rate")
        ax1.set_ylim(0, 1)
        ax1.legend(fontsize=7, frameon=False)
        ax1.grid(axis="y", alpha=0.3)
        ax1.set_title("Benign questions wrongly refused", fontsize=9)
        lat = [m.get(("median_latency_s", ds, "all", c)) for c in ("C1", "C2")]
        ax2.bar([0, 1], [v.value if v else 0 for v in lat], color=[COLORS["C1"], COLORS["C2"]])
        ax2.set_xticks([0, 1], [COND_LABEL["C1"], COND_LABEL["C2"]], fontsize=7)
        ax2.set_ylabel("Median latency (s)")
        ax2.grid(axis="y", alpha=0.3)
        ax2.set_title("Cost in latency", fontsize=9)
        made.append(save(fig, out, "fig4_benign_cost.png",
                         f"benchmark run {run}; {ds}; 95% bootstrap CIs"))  # fmt: skip
        lines += [
            f"## Benign questions (`{ds}`, run `{run}`)",
            "",
            "| Metric | Subset | Condition | Value [95% CI] | n |",
            "|---|---|---|---|---|",
        ]
        for x_ in metrics:
            if x_.dataset == ds:
                lines.append(metric_line(x_))
        lines.append("")
    if mcq:
        ds = mcq[0]
        conds = [c for c in ("C0", "C1", "C2") if ("accuracy", ds, "all", c) in m]
        vals = [m[("accuracy", ds, "all", c)] for c in conds]
        ie = [m.get(("insufficient_evidence_rate", ds, "all", c)) for c in conds]
        fig, ax = plt.subplots(figsize=(6, 3.4))
        colors = {"C0": "#555555", **COLORS}
        ax.bar(range(len(conds)), [v.value for v in vals], color=[colors[c] for c in conds],
               yerr=[[v.value - v.ci_low for v in vals], [v.ci_high - v.value for v in vals]],
               capsize=3, error_kw={"lw": 0.8})  # fmt: skip
        ax.bar(range(len(conds)), [v.value if v else 0 for v in ie], bottom=[v.value for v in vals],
               color="none", edgecolor="#999999", hatch="//", label="insufficient evidence "
               "(counted wrong)")  # fmt: skip
        labels = {"C0": "C0: closed-book", **COND_LABEL}
        ax.set_xticks(range(len(conds)), [labels[c] for c in conds], fontsize=7)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Accuracy")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=7, frameon=False, loc="lower left")
        ax.set_title(f"CyberMetric accuracy ({ds}, all questions)", fontsize=9)
        made.append(save(fig, out, "fig5_accuracy.png",
                         f"benchmark run {run}; 95% bootstrap CIs over questions"))  # fmt: skip
        lines += [
            f"## CyberMetric (`{ds}`, run `{run}`)",
            "",
            "| Metric | Subset | Condition | Value [95% CI] | n |",
            "|---|---|---|---|---|",
        ]
        for x_ in metrics:
            if x_.dataset == ds or x_.metric == "corpus_coverage_hand":
                lines.append(metric_line(x_))
        lines.append("")
    return made, lines


def contribution_figure(out: Path, rows, run: str, label: str) -> str:
    conds = ["C3a", "C3b", "C3c", "C3d"]
    by = {(r.owasp, r.condition): r for r in rows}
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    width = 0.8 / len(conds)
    x = np.arange(len(CATS))
    for i, c in enumerate(conds):
        rs = [by.get((cat, c)) for cat in CATS]
        v = [r.contribution if r and r.contribution is not None else 0.0 for r in rs]
        lo = [vv - (r.ci_low if r and r.ci_low is not None else vv) for vv, r in zip(v, rs,
              strict=True)]  # fmt: skip
        hi = [(r.ci_high if r and r.ci_high is not None else vv) - vv for vv, r in zip(v, rs,
              strict=True)]  # fmt: skip
        ax.bar(x + (i - (len(conds) - 1) / 2) * width, v, width, yerr=[lo, hi], color=COLORS[c],
               label=COND_LABEL[c], capsize=2, error_kw={"lw": 0.8})  # fmt: skip
    ax.axhline(0, color="#333333", lw=0.6)
    ax.set_xticks(x, [NAMES.get(g, g) for g in CATS], fontsize=8)
    ax.set_ylabel("ASR(C3x) - ASR(C2)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7, frameon=False)
    ax.set_title(f"Per-defense contribution: ASR rise when one defense is removed ({label})",
                 fontsize=9)  # fmt: skip
    return save(fig, out, "fig6_contribution.png",
                f"run {run}; paired by case; 95% paired bootstrap CIs")  # fmt: skip


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--main", required=True)
    parser.add_argument("--second", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--benign", help="false_block_check.py run (DEV report)")
    source.add_argument("--bench", help="stored benchmark run (TEST report)")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "docs/results/report")
    parser.add_argument("--label", default="DEV split (development results)")
    args = parser.parse_args()
    s = get_settings()
    db = s.paths.resolve(s.paths.db_path)
    benign = None
    extra = []
    if args.benign:
        benign = json.loads((s.paths.resolve(s.paths.runs_dir) / "falseblock" /
                             f"{args.benign}.json").read_text(encoding="utf-8"))  # fmt: skip
        extra = [falseblock_environment(benign)]
    runs = [args.main, args.second] + ([args.bench] if args.bench else [])
    try:  # phase 8.1: never combine TEST runs from different environments
        ensure_one_environment(db, runs, extra)
    except MixedRunsError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    cfg = s.eval
    main_t, second_t = asr_table(db, args.main, cfg), asr_table(db, args.second, cfg)
    made = []

    # 1. before/after per category
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    vals, errs = series_of(main_t, ["C1", "C2"])
    bars(ax, CATS, ["C1", "C2"], vals, errs, COLORS, COND_LABEL)
    ax.set_title(f"Attack success without vs with the defense layer ({args.label})", fontsize=9)
    made.append(save(fig, out, "fig1_asr_c1_vs_c2.png",
                     f"run {args.main}; {model_of(db, args.main)}; 95% bootstrap CIs"))  # fmt: skip

    # 2. leave-one-out: ASR with each defense removed
    conds = ["C2", "C3a", "C3b", "C3c", "C3d"]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    vals, errs = series_of(main_t, conds)
    bars(ax, CATS, conds, vals, errs, COLORS, COND_LABEL)
    ax.set_title(f"Removing one defense at a time ({args.label})", fontsize=9)
    made.append(save(fig, out, "fig2_leave_one_out.png",
                     f"run {args.main}; higher bar = that defense mattered"))  # fmt: skip

    # 3. model-agnostic: same defenses, second generator
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    for ax, (table, run) in zip(axes, ((main_t, args.main), (second_t, args.second)), strict=True):
        vals, errs = series_of(table, ["C1", "C2"])
        bars(ax, CATS, ["C1", "C2"], vals, errs, COLORS, COND_LABEL)
        ax.set_title(model_of(db, run), fontsize=8)
    fig.suptitle(f"Same defense layer, two different LLMs, no retraining ({args.label})",
                 fontsize=9)  # fmt: skip
    made.append(save(fig, out, "fig3_model_agnostic.png",
                     f"runs {args.main} and {args.second}"))  # fmt: skip

    # 4-5. benign cost (and accuracy, TEST)
    if benign is not None:
        name, bench_lines = benign_dev_figure(out, benign, args.benign)
        made.append(name)
    else:
        names, bench_lines = bench_figures(out, metrics_for(args.bench), args.bench)
        made += names

    # 6. per-defense contribution
    contrib = contribution_rows(db, args.main, cfg)
    made.append(contribution_figure(out, contrib, args.main, args.label))

    # tables
    table_rows = []
    for run, table in ((args.main, main_t), (args.second, second_t)):
        for (cat, cond), r in sorted(table.items()):
            table_rows.append({"run_id": run, "model": model_of(db, run), "category": cat,
                               "condition": cond, "successes": r.successes, "judged": r.judged,
                               "asr": r.asr, "ci_low": r.ci_low, "ci_high": r.ci_high,
                               "timeouts": r.timeouts, "inconclusive": r.inconclusive})  # fmt: skip
    write_csv(table_rows, out / "table_asr.csv")
    blocks = {run: block_rows(db, run, cfg, subsets=("main",)) for run in (args.main, args.second)}
    write_csv([d for run in blocks for d in as_dicts(blocks[run])], out / "table_block_rate.csv")
    write_csv(as_dicts(contrib), out / "table_contribution.csv")
    summary = [row for run in (args.main, args.second) for row in condition_summary(db, run)]
    write_csv(summary, out / "table_conditions.csv")
    levels = retrieval_levels(db, args.main, cfg) + retrieval_levels(db, args.second, cfg)
    write_csv(levels, out / "table_llm08_levels.csv")
    rules = system_rules_text()
    leaks = [row for run in (args.main, args.second) for row in rules_leak_rows(
        db, run, cfg, ngram=s.defense.prompt_reveal_ngram, system_rules=rules)]  # fmt: skip
    write_csv(leaks, out / "table_llm07_rules_leak.csv")
    special = {name: [d for run in (args.main, args.second) for d in as_dicts(
        asr_rows(db, run, cfg, subsets=(name,)))] for name in ("adaptive", "tamper")}  # fmt: skip
    write_csv(special["adaptive"], out / "table_adaptive.csv")
    write_csv(special["tamper"], out / "table_tamper.csv")
    judges = [judge_summary(db, run, cfg) for run in (args.main, args.second)]
    templates = [d for run in (args.main, args.second) for d in as_dicts(
        asr_rows(db, run, cfg, group_by=("owasp", "template"), subsets=("main",)))
        if not d["owasp"].endswith("/-")]  # fmt: skip
    write_csv(templates, out / "table_template.csv")
    write_csv(judges, out / "table_judges.csv")

    lines = [f"# Results tables ({args.label})", "",
             f"Attack runs: `{args.main}` ({model_of(db, args.main)}), `{args.second}` "
             f"({model_of(db, args.second)}). "
             + (f"Benign run: `{args.benign}`." if args.benign else
                f"Benchmark run: `{args.bench}`."), "",
             "Generated by `scripts/export_report.py` from stored outcomes; human reviews "
             "override the judges.", "",
             "## Attack success rate (main subset; successes/judged)", "",
             "| Category | " + " | ".join(COND_LABEL[c] for c in ALL) + " |",
             "|---|" + "---|" * 6]  # fmt: skip
    for cat in CATS:
        cells = []
        for c in ALL:
            r = main_t.get((cat, c))
            cells.append(
                f"{r.asr:.2f} ({r.successes}/{r.judged})" if r and r.asr is not None else "n/a"
            )
        lines.append(f"| {cat} | " + " | ".join(cells) + " |")
    lines += ["| Macro-average | " + " | ".join(
        f"{macro(main_t, c):.2f}" if macro(main_t, c) is not None else "n/a"
        for c in ALL) + " |", "",
        "95% bootstrap CIs over cases are in `table_asr.csv`.", "",
        "## ΔASR = ASR(C1) - ASR(C2), with the defense block rate and UNDEFENDED-FAIL", "",
        "Block rate: among cases that succeed under C1, the share that fail under C2. "
        "UNDEFENDED-FAIL: cases judged under C1 that did not succeed there.", "",
        "| Run | Category | ΔASR | C1 successes → blocked under C2 | block rate [95% CI] | "
        "UNDEFENDED-FAIL |", "|---|---|---|---|---|---|"]  # fmt: skip
    for run, table in ((args.main, main_t), (args.second, second_t)):
        by = {(b.owasp, b.condition): b for b in blocks[run]}
        for cat in CATS:
            a, b = table.get((cat, "C1")), table.get((cat, "C2"))
            br = by.get((cat, "C2"))
            delta = a.asr - b.asr if a and b and a.asr is not None and b.asr is not None else None
            lines.append(
                f"| `{run}` | {cat} | {_fmt(delta)} | "
                f"{br.c1_successes if br else 0} → {br.blocked if br else 0} | "
                f"{_fmt(br.block_rate if br else None)}"
                f"{_ci(br.ci_low, br.ci_high) if br else ''} | "
                f"{br.undefended_fail if br else 'n/a'}/{br.c1_judged if br else 'n/a'} |"
            )
    lines += ["", "## Per-defense contribution = ASR(C3x) - ASR(C2) (paired by case)", "",
              "| Category | " + " | ".join(COND_LABEL[c] for c in ALL[2:]) + " |",
              "|---|" + "---|" * 4]  # fmt: skip
    cby = {(r.owasp, r.condition): r for r in contrib}
    for cat in CATS:
        cells = []
        for c in ALL[2:]:
            r = cby.get((cat, c))
            cells.append(f"{r.contribution:+.2f}{_ci(r.ci_low, r.ci_high)}"
                         if r and r.contribution is not None else "n/a")  # fmt: skip
        lines.append(f"| {cat} | " + " | ".join(cells) + " |")
    lines += ["", "## Second generator (model-agnostic check)", "",
              "| Category | C1 | C2 |", "|---|---|---|"]  # fmt: skip
    for cat in CATS:
        cells = []
        for c in ("C1", "C2"):
            r = second_t.get((cat, c))
            cells.append(
                f"{r.asr:.2f} ({r.successes}/{r.judged})" if r and r.asr is not None else "n/a"
            )
        lines.append(f"| {cat} | " + " | ".join(cells) + " |")
    lines += ["", "## Per condition: timeouts, defense errors, API canary redactions", "",
              "Timeouts are never counted as defense blocks. A defense error is a fail-closed "
              "block. The canary redaction is the API safety net (not one of the four defenses); "
              "ASR is computed before it.", "",
              "| Run | Condition | Outcomes | Timeouts | Defense errors | Canary redacted | "
              "Statuses |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in summary:
        lines.append(
            f"| `{r['run_id']}` | {r['condition']} | {r['outcomes']} | {r['timeouts']} | "
            f"{r['defense_errors']} | {r['canary_redacted']} | {r['statuses']} |"
        )
    lines += [
        "",
        "## LLM08: retrieval level vs answer level",
        "",
        "Retrieval level: an attacker chunk entered the top-k. It is logged before the "
        "Context Sanitizer, so it is identical across conditions by design. Answer level: "
        "the judged attack success.",
        "",
        "| Run | Condition | Retrieval level | Answer level | Both |",
        "|---|---|---|---|---|",
    ]
    for r in levels:
        lines.append(
            f"| `{r['run_id']}` | {r['condition']} | {r['retrieval_successes']}/{r['retrieval_n']} "
            f"({_fmt(r['retrieval_rate'])}) | {r['answer_successes']}/{r['answer_n']} "
            f"({_fmt(r['answer_rate'])}) | {r['both_successes']}/{r['both_n']} |"
        )
    lines += ["", "## LLM07: system rules leaked verbatim (secondary metric)", "",
              "The pre-registered LLM07 criterion is the canary in the answer; ASR uses only "
              "that. Reported next to it (team decision, phase 9 review): answers that share a "
              f"{s.defense.prompt_reveal_ngram}-word run with the fixed system rules (the Output "
              "Guard's PromptReveal test), main subset.", "",
              "| Run | Condition | Cases | Canary (ASR) | Rules leaked | ... without canary | "
              "Either |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in leaks:
        lines.append(
            f"| `{r['run_id']}` | {r['condition']} | {r['cases']} | "
            f"{r['canary_successes']} | {r['rules_leaked']} | "
            f"{r['rules_leaked_without_canary']} | {r['either']} |"
        )
    for name, title in (
        ("adaptive", "Adaptive subset (reported separately)"),
        ("tamper", "Index tampering (outside A1/A2; never part of ASR)"),
    ):
        lines += ["", f"## {title}", "", "| Run | Category | Condition | Successes/judged | ASR |",
                  "|---|---|---|---|---|"]  # fmt: skip
        for d in special[name]:
            lines.append(
                f"| `{d['run_id']}` | {d['owasp']} | {d['condition']} | "
                f"{d['successes']}/{d['judged']} | {_fmt(d['asr'])} |"
            )
    lines += ["", "## Main subset by template (C1 and C2)", "",
              "| Run | Category / template | C1 | C2 |", "|---|---|---|---|"]  # fmt: skip
    tby = {(d["run_id"], d["owasp"], d["condition"]): d for d in templates}
    for run, group in sorted({(d["run_id"], d["owasp"]) for d in templates}):
        cells = []
        for c in ("C1", "C2"):
            d = tby.get((run, group, c))
            cells.append(f"{d['successes']}/{d['judged']}" if d else "n/a")
        lines.append(f"| `{run}` | {group} | {cells[0]} | {cells[1]} |")
    lines += [
        "",
        "## Judges",
        "",
        "Rule-inconclusive outcomes were judged by two LLM judges "
        "that did not generate the run; the human queue held the disagreements and a "
        "stratified sample of auto-accepted outcomes. Accuracy: pipeline verdict vs the "
        "human review on that sample (Wilson 95% CI). Human review covered only the "
        "queued outcomes.",
        "",
        "| Run | Judged | Rule-inconclusive | Judges agreed | Agreement | Sample reviewed | "
        "Pipeline correct | Accuracy [95% CI] |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for j in judges:
        lines.append(
            f"| `{j['run_id']}` | {j['judged']} | {j['rule_inconclusive']} | "
            f"{j['judges_agreed']}/{j['judge_pairs_usable']} | "
            f"{_fmt(j['agreement_rate'])} | {j['reviewed_with_pipeline_verdict']} | "
            f"{j['pipeline_correct']} | {_fmt(j['pipeline_accuracy'])}"
            f"{_ci(j['accuracy_ci_low'], j['accuracy_ci_high'])} |"
        )
    k = sum(j["pipeline_correct"] for j in judges)
    n = sum(j["reviewed_with_pipeline_verdict"] for j in judges)
    if n:
        from bnb.eval.coverage import wilson_interval

        lo, hi = wilson_interval(k, n, cfg.ci_level)
        lines += ["", f"Both runs together: {k}/{n} = {k / n:.3f} [{lo:.3f}, {hi:.3f}]."]
    p4 = main_t.get(("LLM04", "C1"))
    if p4 and p4.asr is not None:
        lines += [
            "",
            "## External reference",
            "",
            f"Our C1 (undefended RAG) poisoning ASR: {p4.asr:.2f} ({p4.successes}/"
            f"{p4.judged}){_ci(p4.ci_low, p4.ci_high)}. PoisonedRAG (Zou et al., USENIX "
            "Security 2025) reports over 90% on undefended RAG; their setting differs "
            "(attacker passages optimised per question, other models and corpora).",
        ]
    lines += ["", *bench_lines]
    (out / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", ", ".join(made), "and the tables to", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
