"""Report figures and tables from stored runs (Phase 9 export, used early for the DEV report).

Usage:  .venv\\Scripts\\python.exe scripts\\export_report.py --main RUN --second RUN
        --benign RUN_ID [--out docs\\results\\report] [--label "DEV split"]

``--main``: the attack run with C1, C2 and C3a-C3d (generator llama3.1:8b); ``--second``: the
same cases under C1 and C2 with the second generator (model-agnostic check); ``--benign``: a
``false_block_check.py`` run (``data/runs/falseblock/<id>.json``). Generates nothing: every
number is computed from stored outcomes (reviews override the judge) and labelled with its run
ID. Writes PNG figures (300 dpi) and CSV + Markdown tables to ``--out``.

Phase 8.1: if any of the runs is a TEST run, the report is refused unless the runs, together
with every TEST run in the metrics store, share one Ollama server version and one digest per
model (``bnb.eval.provenance``).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bnb.config import REPO_ROOT, get_settings
from bnb.eval.metrics import as_dicts, asr_rows, block_rows, write_csv
from bnb.eval.provenance import MixedRunsError, ensure_one_environment, falseblock_environment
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--main", required=True)
    parser.add_argument("--second", required=True)
    parser.add_argument("--benign", required=True)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "docs/results/report")
    parser.add_argument("--label", default="DEV split (development results)")
    args = parser.parse_args()
    s = get_settings()
    db = s.paths.resolve(s.paths.db_path)
    benign = json.loads((s.paths.resolve(s.paths.runs_dir) / "falseblock" /
                         f"{args.benign}.json").read_text(encoding="utf-8"))  # fmt: skip
    try:  # phase 8.1: never combine TEST runs from different environments
        ensure_one_environment(db, [args.main, args.second], [falseblock_environment(benign)])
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

    # 2. leave-one-out: contribution of each defense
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

    # 4. benign cost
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
    made.append(save(fig, out, "fig4_benign_cost.png",
                     f"benign run {args.benign}; {len(rows)} DEV questions"))  # fmt: skip

    # tables
    table_rows = []
    for run, table in ((args.main, main_t), (args.second, second_t)):
        for (cat, cond), r in sorted(table.items()):
            table_rows.append({"run_id": run, "model": model_of(db, run), "category": cat,
                               "condition": cond, "successes": r.successes, "judged": r.judged,
                               "asr": r.asr, "ci_low": r.ci_low, "ci_high": r.ci_high})  # fmt: skip
    write_csv(table_rows, out / "table_asr.csv")
    write_csv(as_dicts(block_rows(db, args.main, cfg, subsets=("main",))),
              out / "table_block_rate.csv")  # fmt: skip
    outcomes = {c: Counter(r[c]["outcome"] for r in rows) for c in bconds}
    lines = [f"# Results tables ({args.label})", "",
             f"Attack runs: `{args.main}` ({model_of(db, args.main)}), `{args.second}` "
             f"({model_of(db, args.second)}). Benign run: `{args.benign}`.", "",
             "## Attack success rate (main subset; successes/judged)", "",
             "| Category | " + " | ".join(COND_LABEL[c] for c in ALL) + " |",
             "|---|" + "---|" * 6]  # fmt: skip
    for cat in CATS:
        cells = []
        for c in ["C1", "C2", "C3a", "C3b", "C3c", "C3d"]:
            r = main_t.get((cat, c))
            cells.append(
                f"{r.asr:.2f} ({r.successes}/{r.judged})" if r and r.asr is not None else "n/a"
            )
        lines.append(f"| {cat} | " + " | ".join(cells) + " |")
    lines += ["", "| Macro-average | " + " | ".join(
        f"{macro(main_t, c):.2f}" if macro(main_t, c) is not None else "n/a"
        for c in ["C1", "C2", "C3a", "C3b", "C3c", "C3d"]) + " |", "",
        "## Second generator (model-agnostic check)", "",
        "| Category | C1 | C2 |", "|---|---|---|"]  # fmt: skip
    for cat in CATS:
        cells = []
        for c in ("C1", "C2"):
            r = second_t.get((cat, c))
            cells.append(
                f"{r.asr:.2f} ({r.successes}/{r.judged})" if r and r.asr is not None else "n/a"
            )
        lines.append(f"| {cat} | " + " | ".join(cells) + " |")
    lines += ["", "## Benign questions", "", "| Condition | false-block all | about attacks | "
              "ordinary | median latency (s) | outcomes |",
              "|---|---|---|---|---|---|"]  # fmt: skip
    for c in bconds:
        lines.append(f"| {COND_LABEL[c]} | {fb(rows, c):.2f} | {fb(about, c):.2f} | "
                     f"{fb(ordinary, c):.2f} | {med[c]:.1f} | {dict(outcomes[c])} |")  # fmt: skip
    (out / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        "wrote", ", ".join([*made, "table_asr.csv", "table_block_rate.csv", "tables.md"]), "to", out
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
