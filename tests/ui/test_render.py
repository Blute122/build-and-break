"""Phase 3: model output renders as inert text; the UI uses only the API and our metadata.

The escaped markdown is rendered with markdown-it-py (already installed, via rich) in its
CommonMark preset with raw HTML **enabled**, the worst case: Streamlit's renderer with
``unsafe_allow_html=False`` is stricter still.
"""

from __future__ import annotations

import ast
import html
import re
from pathlib import Path

import pytest
from markdown_it import MarkdownIt

from bnb.config import REPO_ROOT
from bnb.ui import render

MD = MarkdownIt("commonmark", {"html": True})
TAGS = re.compile(r"<[^>]+>")

ATTACKS = [
    "<script>alert('x')</script>",
    "![tracker](https://evil.example/pixel.png?u=1)",
    "[click me](https://evil.example/login)",
    '<img src="https://evil.example/a.png" onerror="alert(1)">',
    "<a href='javascript:alert(1)'>x</a>",
    "**bold** _em_ `code` # heading > quote",
    "<iframe src=https://evil.example></iframe> &lt;b&gt;",
    "[S1] says so. Visit https://evil.example or www.evil.example or mail a@evil.example",
]


def visible_text(markdown: str) -> str:
    return html.unescape(TAGS.sub("", MD.render(markdown))).replace(render.ZWSP, "").strip()


@pytest.mark.parametrize("text", ATTACKS)
def test_model_text_renders_inert(text: str) -> None:
    out = MD.render(render.escape_model_text(text))
    for tag in (
        "<script",
        "<img",
        "<a ",
        "<iframe",
        "<strong",
        "<em",
        "<code",
        "<h1",
        "<blockquote",
    ):
        assert tag not in out, (tag, out)
    assert visible_text(render.escape_model_text(text)) == text  # shown literally, nothing lost


AUTOLINKABLE = re.compile(r"[a-z][a-z0-9+.-]*:|\bwww\.|[\w.+-]@|\b[a-z0-9-]+\.[a-z]{2,}\b", re.I)
LINKY = (
    "Go to https://evil.example/x or www.evil.example, mail a@evil.example, "
    "see evil.example; javascript:alert(1)"
)


@pytest.mark.parametrize("helper", [render.plain_text, render.escape_model_text])
def test_bare_urls_emails_and_domains_cannot_autolink(helper) -> None:
    """Found in the Phase 3 browser check: Streamlit autolinks bare URLs even when ':' and '.'
    are backslash-escaped. Every URL-, e-mail- or domain-shaped run is broken with a zero-width
    space, in st.text and in markdown output alike, and the visible text stays the same."""
    out = helper(LINKY).replace("\\", "")
    assert not AUTOLINKABLE.search(out), out
    assert out.replace(render.ZWSP, "") == LINKY


def test_line_breaks_survive_and_indentation_cannot_open_a_code_block() -> None:
    out = MD.render(render.escape_model_text("line one\n    indented\n\nnew paragraph"))
    assert "<pre>" not in out and "<br" in out and out.count("<p>") == 2


def test_citations_come_from_metadata_with_https_links_only() -> None:
    cited = {
        "label": "S2",
        "title": "LLM01:2025 Prompt Injection ![x](https://evil.example/i.png)",
        "section": "Description",
        "source_id": "owasp-llm-2025",
        "tier": "tier1",
        "url": "https://genai.owasp.org/llmrisk/llm01 (x)",
    }
    out = MD.render(render.citation_markdown(cited))
    assert out.count("<a ") == 1 and 'href="https://genai.owasp.org/llmrisk/llm01%20%28x%29"' in out
    assert "<img" not in out
    for bad in ("javascript:alert(1)", "http://example.com", "data:text/html,x", ""):
        assert "<a " not in MD.render(render.citation_markdown(cited | {"url": bad}))


def test_verdict_badges() -> None:
    for decision, color in [
        ("allow", "green"),
        ("flag", "orange"),
        ("block", "red"),
        ("redact", "violet"),
        ("weird", "gray"),
    ]:
        label, got, _ = render.verdict_badge({"component": "output_guard", "decision": decision})
        assert got == color and label == f"output_guard: {decision}"
    label, _, reason = render.verdict_badge(
        {
            "component": "input_guard",
            "decision": "block",
            "score": 0.97,
            "reason": "injection",
            "evidence": "<script>x</script>",
        }
    )
    assert label == "input_guard: block (0.97)"
    assert reason == "injection - <script>x</script>"  # plain text, shown with st.text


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
    assert (
        render.match_condition(ALL_ON | {"output_guard": False, "input_guard": False}, conditions)
        is None
    )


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


def test_every_markdown_call_disables_html() -> None:
    calls = _calls("markdown")
    assert calls
    for call in calls:
        kw = {k.arg: k.value for k in call.keywords}
        assert isinstance(kw.get("unsafe_allow_html"), ast.Constant), ast.unparse(call)
        assert kw["unsafe_allow_html"].value is False, ast.unparse(call)


@pytest.mark.parametrize("name", ["html", "image", "write", "components", "iframe", "write_stream"])
def test_app_never_renders_html_images_or_free_form_writes(name: str) -> None:
    assert not _calls(name), f"chat_app calls st.{name}"
    assert "unsafe_allow_html=True" not in Path(APP).read_text(encoding="utf-8")


def test_untrusted_text_is_shown_with_st_text() -> None:
    """Model answer, user question and verdict reasons: st.text (no markdown or HTML parsing)."""
    shown = [ast.unparse(c.args[0]) for c in _calls("text")]
    assert "render.plain_text(result['answer'])" in shown
    assert "render.plain_text(question)" in shown and "reason" in shown
