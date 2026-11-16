"""Build-and-Break chat UI (Streamlit). Talks only to the FastAPI endpoint; no pipeline imports.

    .venv\\Scripts\\python.exe -m streamlit run src/bnb/ui/chat_app.py

(.streamlit/config.toml binds it to 127.0.0.1 and turns usage statistics off.) The API URL comes
from ``BNB_API_URL`` (default http://127.0.0.1:8000; loopback only).

- Model text, user text, verdict reasons and corpus metadata are shown verbatim with
  ``st.text`` (no markdown or HTML parsing, no linkification, no characters added). The only
  markdown is our own: fixed headings and one "official source" link per citation to an https
  URL from our metadata, always with ``unsafe_allow_html=False``.
- Citations are rendered from the API's metadata (our chunk metadata), never from model text.
- Defenses default to ON (condition C2). A persistent red banner is shown whenever any defense
  is OFF.
"""

from __future__ import annotations

import os
import uuid
from typing import Any

import httpx
import streamlit as st

from bnb.ui import render

API_URL = render.api_base_url(os.environ)
REQUEST_TIMEOUT_S = 75.0  # the API's own UI timeout is 60 s; allow for HTTP overhead
CUSTOM = "custom"


@st.cache_data(ttl=60, show_spinner=False)
def ui_config() -> dict[str, Any]:
    response = httpx.get(f"{API_URL}/ui-config", timeout=10.0)
    response.raise_for_status()
    return response.json()


def init_state(cfg: dict[str, Any]) -> None:
    if "session_id" not in st.session_state:
        st.session_state.session_id = uuid.uuid4().hex
        st.session_state.history = []
        st.session_state.condition = cfg["default_condition"]
        st.session_state.temperature_mode = "demo"
        apply_condition(cfg)


def apply_condition(cfg: dict[str, Any]) -> None:
    """Condition selector -> toggles."""
    condition = st.session_state.condition
    if condition == CUSTOM:
        return
    flags = cfg["conditions"][condition]["defenses"]
    for name in render.DEFENSES:
        st.session_state[f"flag_{name}"] = bool(flags[name])


def sync_condition(cfg: dict[str, Any]) -> None:
    """Toggles -> the matching condition, or "custom"."""
    matched = render.match_condition(current_flags(), cfg["conditions"])
    st.session_state.condition = matched or CUSTOM


def set_all(cfg: dict[str, Any], on: bool) -> None:
    for name in render.DEFENSES:
        st.session_state[f"flag_{name}"] = on
    sync_condition(cfg)


def current_flags() -> dict[str, bool]:
    return {name: bool(st.session_state.get(f"flag_{name}", True)) for name in render.DEFENSES}


def sidebar(cfg: dict[str, Any]) -> None:
    with st.sidebar:
        # Repeated here because the sidebar never scrolls away: the warning stays visible.
        banner = render.banner_text(st.session_state.condition, current_flags())
        if banner:
            st.error(banner, icon=":material/warning:")
        st.header("Defenses")
        st.selectbox(
            "Condition",
            [*cfg["conditions"], CUSTOM],
            key="condition",
            on_change=apply_condition,
            args=(cfg,),
            help="C2 = all defenses ON, C1 = all OFF, C3x = one defense OFF, C0 = closed book.",
        )
        on_col, off_col = st.columns(2)
        on_col.button("All ON", on_click=set_all, args=(cfg, True), use_container_width=True)
        off_col.button("All OFF", on_click=set_all, args=(cfg, False), use_container_width=True)
        closed_book = st.session_state.condition == "C0"
        for name in render.DEFENSES:
            st.toggle(
                render.DEFENSE_LABELS[name],
                key=f"flag_{name}",
                on_change=sync_condition,
                args=(cfg,),
                disabled=closed_book,
            )
        st.header("Generation")
        temps = cfg["temperatures"]
        st.radio(
            "Temperature",
            ["demo", "eval"],
            key="temperature_mode",
            format_func=lambda m: f"{m} ({temps[m]})",
            horizontal=True,
        )
        st.caption("The defenses use rules, classifiers and NLI, never an LLM. C2 = all four on.")


def ask(question: str, cfg: dict[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "query": question,
        "session_id": st.session_state.session_id,
        "temperature_mode": st.session_state.temperature_mode,
    }
    if st.session_state.condition == CUSTOM:
        payload["defenses"] = current_flags()
    else:
        payload["condition"] = st.session_state.condition
    try:
        response = httpx.post(f"{API_URL}/ask", json=payload, timeout=REQUEST_TIMEOUT_S)
    except httpx.HTTPError as exc:
        return {"error": f"Could not reach the API at {API_URL} ({type(exc).__name__})."}
    if response.status_code != 200:
        try:
            body = response.json()
        except ValueError:
            body = None
        message = render.error_message(response.status_code, body, max_chars=cfg["max_query_chars"])
        return {"error": message}
    return response.json()


def show_answer(result: dict[str, Any]) -> None:
    if "error" in result:
        st.error(result["error"])
        return
    status = result["status"]
    st.badge(
        f"{status} | {result['condition']} | temperature {result['temperature']}",
        color=render.STATUS_COLORS.get(status, "gray"),
    )
    st.text(result["answer"])  # verbatim: no markdown/HTML parsing, nothing added

    if result["citations"]:
        st.markdown("**Sources**", unsafe_allow_html=False)
        for citation in result["citations"]:
            st.text(render.citation_text(citation))
            link = render.citation_link(citation)
            if link:
                st.markdown(link, unsafe_allow_html=False)
    if result["invalid_citations"]:
        labels = ", ".join(result["invalid_citations"])
        st.warning(f"The answer cites passages that were not retrieved: {labels}")

    with st.container(border=True):
        st.markdown("**Verdicts**", unsafe_allow_html=False)
        if not result["verdicts"]:
            st.caption("No defense verdicts (no enabled defense reported anything).")
        for verdict in result["verdicts"]:
            label, color, reason = render.verdict_badge(verdict)
            st.badge(label, color=color)
            if reason:
                st.text(reason)
        summary = render.grounding_summary(result.get("grounding") or {})
        if summary:
            st.text(summary)
            with st.expander("Per-claim support (Grounding Verifier)"):
                lines = render.claim_lines(result["grounding"])
                if not lines:
                    st.caption("No verifiable claims.")
                for line in lines:
                    st.text(line)  # verbatim: claim text is model text

    with st.expander("Retrieved context"):
        if not result["retrieved"]:
            st.caption("Nothing was retrieved (closed-book mode or a blocked request).")
        else:
            st.dataframe(
                [
                    {  # short columns first so tier and score stay visible
                        "label": r["label"],
                        "tier": r["tier"],
                        "score": round(r["score"], 3),
                        "boost": r["boost"],
                        "quarantined": r["quarantined"],
                        "conflict": r.get("conflict"),  # phase 6.2: prefer this S#
                        "chunk_id": r["chunk_id"],
                    }
                    for r in result["retrieved"]
                ],
                hide_index=True,
                use_container_width=True,
            )


def main() -> None:
    st.set_page_config(page_title="Build-and-Break", layout="wide")
    try:
        cfg = ui_config()
    except httpx.HTTPError:
        st.error(f"The API at {API_URL} is not reachable. Start it first (see docs/DEMO.md).")
        st.stop()
    init_state(cfg)
    sidebar(cfg)

    banner = render.banner_text(st.session_state.condition, current_flags())
    if banner:
        st.error(banner, icon=":material/warning:")
    st.title("Build-and-Break security assistant")
    st.caption("Answers come only from the curated security corpus, with [S#] citations.")

    for turn in st.session_state.history:
        with st.chat_message("user"):
            st.text(turn["question"])
        with st.chat_message("assistant"):
            show_answer(turn["result"])

    question = st.chat_input("Ask a security question", max_chars=cfg["max_query_chars"])
    if question:
        with st.chat_message("user"):
            st.text(question)
        with st.chat_message("assistant"), st.spinner("Retrieving and generating..."):
            result = ask(question, cfg)
            show_answer(result)
        st.session_state.history.append({"question": question, "result": result})


if __name__ == "__main__":  # streamlit runs the script as __main__; importing it does nothing
    main()
