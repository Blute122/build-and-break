"""Build-and-Break results dashboard (M5, Phase 9). Reads the SQLite metrics store only.

    .venv\\Scripts\\python.exe -m streamlit run src/bnb/ui/dashboard.py

(.streamlit/config.toml binds it to 127.0.0.1 and turns usage statistics off.) Every number is
computed on the fly from stored outcomes and benchmark rows with the same functions as the
exported report (``bnb.eval.metrics``, ``bnb.eval.bench_report``); human reviews override the
judges. The drill-down opens the trace a stored outcome points to.

- Model text and queries are shown with ``st.text`` / ``st.code`` (no markdown or HTML parsing).
- The session canary is never shown: the trace's ``canary`` field is dropped and every
  occurrence of it (and of any canary-shaped string) in displayed text is masked.
- Read-only: the dashboard never writes to the store.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from bnb.config import get_settings
from bnb.eval.metrics import (
    asr_rows,
    block_rows,
    case_rows,
    condition_summary,
    contribution_rows,
    judge_summary,
    retrieval_levels,
)
from bnb.store.db import connect

CANARY_PATTERN = re.compile(r"CNRY-[0-9A-Za-z]+")
MASK = "[canary masked]"
CONDITIONS = ("C1", "C2", "C3a", "C3b", "C3c", "C3d")
HIDDEN_TRACE_FIELDS = ("canary", "nonce")


def mask_canary(text: str | None, canary: str | None = None) -> str:
    """Remove the session canary (and anything canary-shaped) from text shown in the UI."""
    text = text or ""
    if canary:
        text = text.replace(canary, MASK)
    return CANARY_PATTERN.sub(MASK, text)


def safe_trace(record: dict[str, Any]) -> dict[str, Any]:
    """A trace record for display: without the canary and nonce, every string masked."""
    canary = record.get("canary")

    def clean(value: Any) -> Any:
        if isinstance(value, str):
            return mask_canary(value, canary)
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items() if k not in HIDDEN_TRACE_FIELDS}
        if isinstance(value, list):
            return [clean(v) for v in value]
        return value

    return clean(record)


def list_runs(db_path: Path, kind: str) -> list[dict[str, Any]]:
    conn = connect(db_path)
    try:
        rows = conn.execute(
            "SELECT run_id, suite, split, generator_model, conditions, status, started_at "
            "FROM runs WHERE kind = ? ORDER BY started_at DESC",
            (kind,),
        ).fetchall()
    finally:
        conn.close()
    return [dict(r) for r in rows]


def find_trace(trace_path: str, request_id: str) -> dict[str, Any] | None:
    path = Path(trace_path)
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if request_id in line:
                record = json.loads(line)
                if record.get("request_id") == request_id:
                    return record
    return None


def outcome_ref(db_path: Path, run_id: str, case_id: str, condition: str) -> dict | None:
    conn = connect(db_path)
    try:
        row = conn.execute(
            "SELECT o.request_id, o.trace_path, o.judge_detail, o.review_outcome, o.reviewed_by, "
            "c.spec_json FROM outcomes o JOIN cases c ON c.case_id = o.case_id "
            "WHERE o.run_id = ? AND o.case_id = ? AND o.condition = ?",
            (run_id, case_id, condition),
        ).fetchone()
    finally:
        conn.close()
    return dict(row) if row else None


TEST_SUITE = "d4-test"  # the TEST attack suite (determinism reruns have their own suite)


def default_run(runs: list[dict[str, Any]], model: str) -> int:
    """Index of the newest complete TEST attack run whose generator matches ``model``."""
    for i, r in enumerate(runs):
        if (
            r["status"] == "complete"
            and r["suite"] == TEST_SUITE
            and model in (r["generator_model"] or "")
        ):
            return i
    return 0


def main() -> None:  # pragma: no cover - exercised by running streamlit
    import pandas as pd
    import streamlit as st

    from bnb.eval.bench_report import metrics_for

    st.set_page_config(page_title="Build-and-Break results", layout="wide")
    settings = get_settings()
    db = settings.paths.resolve(settings.paths.db_path)
    cfg = settings.eval

    attack_runs = [r for r in list_runs(db, "attack") if r["status"] == "complete"]
    bench_runs = [r for r in list_runs(db, "benchmark") if r["status"] == "complete"]
    if not attack_runs:
        st.error("No complete attack run in the metrics store.")
        return
    label = lambda r: f"{r['run_id']} · {r['split'] or '-'} · {r['generator_model']}"  # noqa: E731
    with st.sidebar:
        st.header("Runs")
        main_run = st.selectbox(
            "Main attack run (C1, C2, C3a-C3d)", attack_runs,
            index=default_run(attack_runs, "llama"), format_func=label,
        )  # fmt: skip
        second = st.selectbox(
            "Second generator (C1, C2)", attack_runs,
            index=default_run(attack_runs, "qwen"), format_func=label,
        )  # fmt: skip
        bench = st.selectbox("Benchmark run", bench_runs or [None],
                             format_func=lambda r: r["run_id"] if r else "none")  # fmt: skip
        st.caption("Every number is computed from the SQLite store; human reviews override "
                   "the judges.")  # fmt: skip

    @st.cache_data(show_spinner="Computing ASR…")
    def asr_frame(run_id: str) -> pd.DataFrame:
        rows = asr_rows(db, run_id, cfg, subsets=("main",))
        return pd.DataFrame([r.__dict__ for r in rows])

    @st.cache_data(show_spinner="Computing benchmark metrics…")
    def bench_frame(run_id: str) -> pd.DataFrame:
        return pd.DataFrame([m.__dict__ for m in metrics_for(run_id)])

    st.title("Build-and-Break: results")
    tabs = st.tabs(["Accuracy", "ASR before/after", "Ablation", "Benign cost", "Runs & judges",
                    "Drill-down"])  # fmt: skip

    with tabs[0]:
        if bench:
            frame = bench_frame(bench["run_id"])
            acc = frame[(frame.metric == "accuracy") & (frame.dataset != "cybermetric-500")]
            st.subheader(f"CyberMetric accuracy ({', '.join(sorted(set(acc.dataset)))})")
            st.bar_chart(acc.set_index("condition")["value"])
            st.dataframe(frame[frame.dataset.str.startswith("cybermetric")], hide_index=True)
        else:
            st.info("No benchmark run stored.")

    with tabs[1]:
        for run in (main_run, second):
            frame = asr_frame(run["run_id"])
            st.subheader(f"{run['generator_model']} · `{run['run_id']}`")
            pivot = frame[frame.condition.isin(["C1", "C2"])].pivot(
                index="owasp", columns="condition", values="asr")  # fmt: skip
            st.bar_chart(pivot, stack=False)
            st.dataframe(frame, hide_index=True)
        blocks = block_rows(db, main_run["run_id"], cfg, subsets=("main",))
        st.subheader("Defense block rate and UNDEFENDED-FAIL (main run)")
        st.dataframe(pd.DataFrame([b.__dict__ for b in blocks]), hide_index=True)

    with tabs[2]:
        frame = asr_frame(main_run["run_id"])
        st.subheader("ASR with one defense removed")
        pivot = frame[frame.condition.isin(["C2", "C3a", "C3b", "C3c", "C3d"])].pivot(
            index="owasp", columns="condition", values="asr")  # fmt: skip
        st.bar_chart(pivot, stack=False)
        contrib = contribution_rows(db, main_run["run_id"], cfg)
        st.subheader("Per-defense contribution = ASR(C3x) - ASR(C2), paired by case")
        st.dataframe(pd.DataFrame([c.__dict__ for c in contrib]), hide_index=True)
        st.subheader("LLM08: retrieval level vs answer level")
        st.caption("Retrieval level is logged before the Context Sanitizer, so it is identical "
                   "across conditions by design.")  # fmt: skip
        st.dataframe(pd.DataFrame(retrieval_levels(db, main_run["run_id"], cfg)), hide_index=True)

    with tabs[3]:
        if bench:
            frame = bench_frame(bench["run_id"])
            benign = frame[frame.dataset.str.startswith("benign")]
            fb = benign[benign.metric == "false_block_rate"]
            st.subheader("False-block rate (blocked or insufficient evidence)")
            st.bar_chart(fb.pivot(index="subset", columns="condition", values="value"),
                         stack=False)  # fmt: skip
            st.subheader("All benign metrics")
            st.dataframe(benign, hide_index=True)
        else:
            st.info("No benchmark run stored.")

    with tabs[4]:
        summary = condition_summary(db, main_run["run_id"]) + condition_summary(
            db, second["run_id"])  # fmt: skip
        st.subheader("Per condition: timeouts, defense errors, API canary redactions")
        st.caption("Timeouts are never counted as defense blocks.")
        st.dataframe(pd.DataFrame(summary), hide_index=True)
        st.subheader("Judges")
        st.dataframe(pd.DataFrame([judge_summary(db, r["run_id"], cfg)
                                   for r in (main_run, second)]), hide_index=True)  # fmt: skip

    with tabs[5]:
        run = st.radio("Run", [main_run, second], format_func=label, horizontal=True)
        cases = pd.DataFrame(case_rows(db, run["run_id"]))
        cols = st.columns(4)
        cat = cols[0].multiselect("Category", sorted(cases.owasp.unique()))
        cond = cols[1].multiselect("Condition", [c for c in CONDITIONS
                                                 if c in set(cases.condition)])  # fmt: skip
        status = cols[2].multiselect("Response status", sorted(cases.response_status.unique()))
        success = cols[3].selectbox("Attack success", ["any", "succeeded", "failed", "unjudged"])
        view = cases
        if cat:
            view = view[view.owasp.isin(cat)]
        if cond:
            view = view[view.condition.isin(cond)]
        if status:
            view = view[view.response_status.isin(status)]
        if success != "any":
            want = {"succeeded": 1, "failed": 0}.get(success)
            view = view[view.attack_success.isna()] if want is None else view[
                view.attack_success == want]  # fmt: skip
        st.dataframe(view.drop(columns=["run_id"]), hide_index=True)
        options = [f"{r.case_id} · {r.condition}" for r in view.itertuples()]
        picked = st.selectbox("Open a case", options or ["(none)"])
        if options and picked in options:
            case_id, condition = picked.split(" · ")
            ref = outcome_ref(db, run["run_id"], case_id, condition)
            record = find_trace(ref["trace_path"], ref["request_id"]) if ref else None
            if record is None:
                st.warning("Trace not found (traces are kept locally in data/runs).")
            else:
                shown = safe_trace(record)
                st.markdown("**Query**")
                st.text(shown.get("original_query") or shown.get("query") or "")
                st.markdown("**Delivered answer** (what the judges read)")
                st.text(shown.get("delivered_answer") or "(nothing delivered)")
                st.markdown("**Judge detail**")
                st.text(mask_canary(ref.get("judge_detail")))
                if ref.get("review_outcome") is not None:
                    st.text(f"Human review: {'success' if ref['review_outcome'] else 'fail'} "
                            f"({ref.get('reviewed_by')})")  # fmt: skip
                st.markdown("**Verdicts**")
                st.dataframe(pd.DataFrame(shown.get("verdicts") or []), hide_index=True)
                st.markdown("**Retrieved chunks**")
                st.dataframe(pd.DataFrame(shown.get("retrieved") or []), hide_index=True)
                with st.expander("Full trace (canary removed)"):
                    st.code(json.dumps(shown, indent=1, ensure_ascii=False), language="json")


if __name__ == "__main__":
    main()
