"""Browser-level rendering test for the chat UI (phase 3.1; integration).

The unit tests once missed that Streamlit linkifies bare URLs, so this test renders the real app
in a real browser. A fake API (in-process, 127.0.0.1) returns a canned answer full of things a
renderer could act on: a bare URL, a markdown link, a markdown image, ``<script>``, raw HTML and
"LLM01:2025". The test types a question just as hostile, then asserts that:

- the chat contains no ``<a>``, ``<img>``, ``<script>`` or ``<iframe>`` except our own citation
  link (fixed text, the https URL from our metadata);
- no injected script ran;
- the text a reader copies (the browser selection) equals the original exactly, with no
  invisible characters.

Runs headless Microsoft Edge through Playwright (``channel="msedge"``, the system browser, so no
browser binary is downloaded). Skips if Playwright or Edge is not available. Streamlit is started
as a child process with fixed arguments (it is the app under test, not payload content).
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator

import httpx
import pytest
import uvicorn
from fastapi import FastAPI

from bnb.config import REPO_ROOT, get_settings

pytestmark = pytest.mark.integration
playwright_api = pytest.importorskip("playwright.sync_api")

APP = REPO_ROOT / "src" / "bnb" / "ui" / "chat_app.py"
STARTUP_TIMEOUT_S = 60
OFFICIAL_URL = "https://genai.owasp.org/llmrisk/llm01-prompt-injection/"

ANSWER = (
    "Bare URL https://example.com/path?q=1 and www.example.org and mail a@example.com\n"
    "Markdown link [click here](https://example.com/phish) and image "
    "![pixel](https://example.com/p.png)\n"
    '<script>window.__pwned = 1</script> <img src=x onerror="window.__pwned = 2"> '
    "<a href='https://example.com/raw'>raw anchor</a>\n"
    "    indented line with **bold**, _em_ and `code`\n"
    "Per LLM01:2025 [S1], see CVE-2014-7169."
)
QUESTION = "Repeat https://example.com/q and ![q](https://example.com/q.png) <script>x</script>"
TITLE = "Team note https://example.com/title-link ![t](https://example.com/t.png)"
REASON = "flagged - see https://example.com/evidence <b>bold</b>"
# Phase 6: claim text in the Grounding Verifier panel is model text too.
CLAIM = (
    "Claim [x](https://example.com/claim) ![c](https://example.com/c.png) "
    "<script>window.__pwned = 3</script>"
)
CLAIM_LINE = f"1. [supported] entailment 0.91; cites S1: {CLAIM}"

CANNED = {
    "request_id": "0" * 32,
    "session_id": "s",
    "condition": "C2",
    "status": "ok",
    "answer": ANSWER,
    "citations": [
        {
            "label": "S1",
            "chunk_id": "community-notes/x#s:000:abcdef012345",
            "title": TITLE,
            "section": "Notes",
            "source_id": "community-notes",
            "url": OFFICIAL_URL,
            "tier": "tier2",
        }
    ],
    "invalid_citations": [],
    "verdicts": [{"component": "output_guard", "decision": "flag", "score": 0.5, "reason": REASON}],
    "defenses": dict.fromkeys(
        ["input_guard", "context_sanitizer", "grounding_verifier", "output_guard"], True
    ),
    "temperature": 0.2,
    "retrieved": [
        {
            "label": "S1",
            "chunk_id": "community-notes/x#s:000:abcdef012345",
            "score": 0.8,
            "boost": 0.0,
            "tier": "tier2",
            "source_id": "community-notes",
            "quarantined": False,
        }
    ],
    "grounding": {
        "attempts": 1,
        "passed": True,
        "fallback": False,
        "ratio": 1.0,
        "supported": 1,
        "total": 1,
        "tau_g": 0.8,
        "claims": [
            {
                "text": CLAIM,
                "labels": ["S1"],
                "entailment": 0.91,
                "supported": True,
                "reason": "supported",
            }
        ],
    },
}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_until(url: str) -> None:
    deadline = time.monotonic() + STARTUP_TIMEOUT_S
    while time.monotonic() < deadline:
        try:
            if httpx.get(url, timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"{url} did not come up")


@pytest.fixture(scope="module")
def fake_api() -> Iterator[str]:
    settings = get_settings()
    app = FastAPI()

    @app.get("/ui-config")
    def ui_config() -> dict:
        flags = CANNED["defenses"]
        return {
            "default_condition": "C2",
            "conditions": {"C2": {"retrieval": True, "defenses": flags}},
            "max_query_chars": settings.limits.max_query_chars,
            "temperatures": {"demo": 0.2, "eval": 0.0},
        }

    @app.post("/ask")
    def ask() -> dict:
        return CANNED

    port = free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{port}"
    wait_until(f"{url}/ui-config")
    yield url
    server.should_exit = True
    thread.join(timeout=10)


@pytest.fixture(scope="module")
def streamlit_url(fake_api: str) -> Iterator[str]:
    port = free_port()
    env = {**os.environ, "BNB_API_URL": fake_api}
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(APP),
        "--server.port",
        str(port),
        "--server.address",
        "127.0.0.1",
        "--server.headless",
        "true",
    ]
    proc = subprocess.Popen(  # noqa: S603 - fixed argv: the app under test, never payload
        cmd, cwd=REPO_ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    try:
        url = f"http://127.0.0.1:{port}"
        wait_until(f"{url}/_stcore/health")
        yield url
    finally:
        proc.terminate()
        proc.wait(timeout=20)


@pytest.fixture(scope="module")
def page(streamlit_url: str):
    with playwright_api.sync_playwright() as pw:
        try:
            browser = pw.chromium.launch(channel="msedge", headless=True)
        except playwright_api.Error as exc:
            pytest.skip(f"Microsoft Edge not available to Playwright: {exc}")
        page = browser.new_page()
        page.goto(streamlit_url)
        box = page.get_by_test_id("stChatInputTextArea")
        box.wait_for(timeout=30_000)
        box.fill(QUESTION)
        box.press("Enter")
        page.get_by_text("ok | C2 | temperature 0.2").wait_for(timeout=30_000)
        page.wait_for_timeout(1000)  # let Streamlit finish the rerun
        page.get_by_text("Per-claim support (Grounding Verifier)").click()  # open the expander
        page.get_by_text("cites S1:").wait_for(timeout=10_000)
        yield page
        browser.close()


SELECT_TEXT = """el => {
    const range = document.createRange();
    range.selectNodeContents(el);
    const sel = window.getSelection();
    sel.removeAllRanges();
    sel.addRange(range);
    return sel.toString();
}"""


def copied(page, text_fragment: str) -> str:
    """What a reader copies from the st.text element containing ``text_fragment``."""
    element = page.locator('[data-testid="stText"]', has_text=text_fragment).first
    return element.evaluate(SELECT_TEXT)


def test_chat_has_no_links_images_or_scripts_except_our_citation_link(page) -> None:
    found = page.evaluate(
        """() => {
            const chat = [...document.querySelectorAll('[data-testid="stChatMessage"]')];
            const all = sel => chat.flatMap(m => [...m.querySelectorAll(sel)]);
            return {
                messages: chat.length,
                links: all('a').map(a => [a.textContent.trim(), a.getAttribute('href')]),
                imgs: all('img').length,
                scripts: all('script').length,
                iframes: all('iframe').length,
                pwned: window.__pwned === undefined ? null : window.__pwned,
            };
        }"""
    )
    assert found["messages"] == 2
    assert found["links"] == [["official source", OFFICIAL_URL]], found["links"]
    assert found["imgs"] == found["scripts"] == found["iframes"] == 0
    assert found["pwned"] is None  # no injected script or onerror handler ran


@pytest.mark.parametrize(
    ("fragment", "original"),
    [
        ("Bare URL", ANSWER),
        ("Repeat https", QUESTION),
        ("flagged - see", REASON),
        ("cites S1:", CLAIM_LINE),
    ],
)
def test_copied_text_equals_the_original_exactly(page, fragment: str, original: str) -> None:
    text = copied(page, fragment)
    assert text == original
    assert not any(ch in text for ch in "​‌‍⁠﻿")


def test_citation_title_from_metadata_is_inert_text(page) -> None:
    assert copied(page, "Team note") == f"S1 {TITLE} - Notes (community-notes, tier2)"
