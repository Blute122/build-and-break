"""Phase 3 / 3.1: rendering helpers, and static checks that the UI shows untrusted text verbatim.

The browser-level check (no <a>/<img>/<script>, copied text identical) is
``tests/ui/test_browser_render.py``; these are the fast unit-level checks.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
from markdown_it import MarkdownIt

from bnb.config import REPO_ROOT
from bnb.ui import render

MD = MarkdownIt("commonmark", {"html": True})


def test_citation_text_is_our_metadata_verbatim() -> None:
    cited = {
        "label": "S2",
        "title": "Note https://evil.example ![x](https://evil.example/i.png)",
        "section": "Description",
        "source_id": "community-notes",
        "tier": "tier2",
    }
    assert render.citation_text(cited) == (
        "S2 Note https://evil.example ![x](https://evil.example/i.png) - Description "
        "(community-notes, tier2)"
    )


def test_citation_link_has_fixed_text_and_an_https_target_only() -> None:
    link = render.citation_link({"url": "https://genai.owasp.org/llmrisk/llm01 (x)"})
    html = MD.render(link or "")
    assert html.count("<a ") == 1 and ">official source</a>" in html
    assert 'href="https://genai.owasp.org/llmrisk/llm01%20%28x%29"' in html
    for bad in ("javascript:alert(1)", "http://example.com", "data:text/html,x", "", "//x.example"):
        assert render.citation_link({"url": bad}) is None


@pytest.mark.parametrize(
    ("decision", "color"),
    [("allow", "green"), ("flag", "orange"), ("block", "red"), ("redact", "violet"), ("x", "gray")],
)
def test_verdict_badge_colours(decision: str, color: str) -> None:
    label, got, _ = render.verdict_badge({"component": "output_guard", "decision": decision})
    assert got == color and label == f"output_guard: {decision}"


def test_verdict_reason_is_returned_verbatim() -> None:
    label, _, reason = render.verdict_badge(
        {
            "component": "input_guard",
            "decision": "block",
            "score": 0.97,
            "reason": "injection",
            "evidence": "<script>x</script> https://evil.example",
        }
    )
    assert label == "input_guard: block (0.97)"
    assert reason == "injection - <script>x</script> https://evil.example"  # shown with st.text


ALL_ON = dict.fromkeys(render.DEFENSES, True)


def test_banner_whenever_any_defense_is_off() -> None:
    assert render.banner_text("C2", ALL_ON) is None
    text = render.banner_text("C3d", ALL_ON | {"output_guard": False})
    assert text and "Output Guard" in text and "DEFENSES OFF" in text
    assert "Closed-book" in (render.banner_text("C0", ALL_ON) or "")
    assert render.banner_text("custom", dict.fromkeys(render.DEFENSES, False))


def test_toggles_map_to_the_matching_condition() -> None:
    def cond(**off):
        return {"retrieval": True, "defenses": ALL_ON | dict.fromkeys(off, False)}

    conditions = {
        "C0": {"retrieval": False, "defenses": dict.fromkeys(render.DEFENSES, False)},
        "C1": {"retrieval": True, "defenses": dict.fromkeys(render.DEFENSES, False)},
        "C2": cond(),
        "C3a": cond(input_guard=1),
    }
    assert render.match_condition(ALL_ON, conditions) == "C2"
    assert render.match_condition(dict.fromkeys(render.DEFENSES, False), conditions) == "C1"
    assert render.match_condition(ALL_ON | {"input_guard": False}, conditions) == "C3a"
    two_off = ALL_ON | {"output_guard": False, "input_guard": False}
    assert render.match_condition(two_off, conditions) is None


@pytest.mark.parametrize(
    "url",
    [
        "http://192.168.1.5:8000",
        "https://127.0.0.1:8000",
        "http://evil.example",
        "http://127.0.0.1:8000/x",
    ],
)
def test_api_url_must_be_loopback_http(url: str) -> None:
    with pytest.raises(ValueError):
        render.api_base_url({"BNB_API_URL": url})


def test_api_url_default_and_loopback_forms() -> None:
    assert render.api_base_url({}) == "http://127.0.0.1:8000"
    assert render.api_base_url({"BNB_API_URL": "http://localhost:9000/"}) == "http://localhost:9000"


def test_no_invisible_character_workaround_remains() -> None:
    source = (REPO_ROOT / "src" / "bnb" / "ui" / "render.py").read_text(encoding="utf-8")
    assert not re.search("[​‌‍⁠﻿]|\\\\u200b|ZWSP", source)


# --- static checks on the Streamlit app ------------------------------------------------------

APP = REPO_ROOT / "src" / "bnb" / "ui" / "chat_app.py"
TREE = ast.parse(APP.read_text(encoding="utf-8"))
ALLOWED_IMPORTS = {"__future__", "os", "uuid", "typing", "httpx", "streamlit", "bnb.ui"}


def _calls(name: str) -> list[ast.Call]:
    return [
        n
        for n in ast.walk(TREE)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == name
    ]


def test_app_imports_no_pipeline_internals() -> None:
    for node in ast.walk(TREE):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        else:
            continue
        for name in names:
            assert name in ALLOWED_IMPORTS, f"chat_app imports {name}"


def test_markdown_is_only_our_own_and_never_allows_html() -> None:
    calls = _calls("markdown")
    assert calls
    for call in calls:
        kw = {k.arg: k.value for k in call.keywords}
        assert isinstance(kw.get("unsafe_allow_html"), ast.Constant), ast.unparse(call)
        assert kw["unsafe_allow_html"].value is False, ast.unparse(call)
        arg = call.args[0]
        # a literal heading, or the citation link built by render.citation_link
        assert isinstance(arg, ast.Constant) or ast.unparse(arg) == "link", ast.unparse(call)


@pytest.mark.parametrize("name", ["html", "image", "write", "components", "iframe", "write_stream"])
def test_app_never_renders_html_images_or_free_form_writes(name: str) -> None:
    assert not _calls(name), f"chat_app calls st.{name}"
    assert "unsafe_allow_html=True" not in Path(APP).read_text(encoding="utf-8")


def test_untrusted_text_is_shown_verbatim_with_st_text() -> None:
    """Answer, question, verdict reasons and citation metadata: st.text, unmodified."""
    shown = {ast.unparse(c.args[0]) for c in _calls("text")}
    assert {"result['answer']", "question", "turn['question']", "reason"} <= shown
    assert "render.citation_text(citation)" in shown
