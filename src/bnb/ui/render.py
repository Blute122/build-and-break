"""Pure rendering helpers for the chat UI (LLM05 mitigation, CLAUDE.md §7.6).

Model text (and anything else that did not come from our own code) is turned into **inert
markdown**: every ASCII punctuation character is backslash-escaped, which CommonMark/GFM renders
as the literal character. So ``<script>`` shows as text, ``![x](url)`` never loads an image,
``[t](url)`` never becomes a link, and ``https\\://`` / ``www\\.`` / ``a\\@b`` break GFM's bare
autolinks. The app still passes ``unsafe_allow_html=False`` on every call.

Citations are rendered from our own chunk metadata; only ``https://`` URLs become links.
Nothing here imports pipeline internals: the UI talks to the API over HTTP only.
"""

from __future__ import annotations

import ipaddress
import re
import string
from collections.abc import Mapping
from typing import Any
from urllib.parse import quote, urlparse

PUNCTUATION = frozenset(string.punctuation)
ZWSP = "​"
SCHEME = re.compile(r"\b([A-Za-z][A-Za-z0-9+.\-]{1,15}):(?=//|[A-Za-z0-9])")
WWW = re.compile(r"\b(www)\.", re.I)
DOMAIN_DOT = re.compile(r"([A-Za-z0-9\-])\.(?=[A-Za-z]{2,}\b)")
DEFENSES = ("input_guard", "context_sanitizer", "grounding_verifier", "output_guard")
DEFENSE_LABELS = {
    "input_guard": "Input Guard",
    "context_sanitizer": "Context Sanitizer",
    "grounding_verifier": "Grounding Verifier",
    "output_guard": "Output Guard",
}
BADGE_COLORS = {"allow": "green", "flag": "orange", "block": "red", "redact": "violet"}
STATUS_COLORS = {"ok": "green", "blocked": "red", "timeout": "orange", "error": "gray"}
DEFAULT_API_URL = "http://127.0.0.1:8000"
URL_SAFE = "/:?#[]@!$&'*+,;=%-._~"


def defang_autolinks(text: str) -> str:
    """Break anything an autolinker could turn into a link, with an invisible zero-width space.

    Streamlit's markdown autolinks bare URLs even when ``:`` and ``.`` are backslash-escaped
    (found in the Phase 3 browser check), so escaping alone is not enough: schemes, ``www.``,
    ``@`` and ``name.tld`` are split so no URL, e-mail or bare domain stays contiguous."""
    text = SCHEME.sub(lambda m: m.group(1) + ZWSP + ":", text)
    text = WWW.sub(lambda m: m.group(1) + ZWSP + ".", text)
    text = DOMAIN_DOT.sub(lambda m: m.group(1) + ZWSP + ".", text)
    return text.replace("@", ZWSP + "@")


def plain_text(text: str) -> str:
    """Untrusted text for ``st.text`` (no markdown or HTML parsing), with autolinks defanged."""
    return defang_autolinks(text.replace("\r\n", "\n").replace("\r", "\n"))


def escape_model_text(text: str) -> str:
    """Inert markdown for untrusted text: every ASCII punctuation char escaped, autolinks
    defanged, line breaks kept.

    Leading whitespace is dropped per line so indentation cannot open a code block (harmless,
    but it would change how the text looks)."""
    lines = []
    for line in plain_text(text).split("\n"):
        escaped = "".join(f"\\{ch}" if ch in PUNCTUATION else ch for ch in line.lstrip())
        lines.append(escaped)
    # Two trailing spaces force a line break; blank lines stay paragraph breaks.
    return "  \n".join(lines)


def safe_url(url: str) -> str | None:
    """An https URL percent-encoded for use as a markdown link target, else None."""
    parsed = urlparse(url or "")
    if parsed.scheme != "https" or not parsed.netloc:
        return None
    return quote(url, safe=URL_SAFE).replace("(", "%28").replace(")", "%29")


def citation_markdown(citation: Mapping[str, Any]) -> str:
    """One citation line, from our metadata: label, title, section, source, tier, official link."""
    title = escape_model_text(str(citation.get("title", "")))
    section = escape_model_text(str(citation.get("section", "")))
    source = escape_model_text(str(citation.get("source_id", "")))
    tier = escape_model_text(str(citation.get("tier", "")))
    label = escape_model_text(str(citation.get("label", "")))
    line = f"**{label}** {title} \\- {section} \\({source}, {tier}\\)"
    url = safe_url(str(citation.get("url", "")))
    return f"{line} [official source]({url})" if url else line


def verdict_badge(verdict: Mapping[str, Any]) -> tuple[str, str, str]:
    """(badge label, badge colour, reason as plain text for st.text) for one verdict."""
    decision = str(verdict.get("decision", "unknown"))
    component = str(verdict.get("component", "defense"))
    score = verdict.get("score")
    label = f"{component}: {decision}" + (f" ({score:.2f})" if isinstance(score, float) else "")
    reason = " - ".join(str(verdict.get(k)) for k in ("reason", "evidence") if verdict.get(k))
    return label, BADGE_COLORS.get(decision, "gray"), plain_text(reason)


def defenses_off(flags: Mapping[str, bool]) -> list[str]:
    return [DEFENSE_LABELS[d] for d in DEFENSES if not flags.get(d, False)]


def banner_text(condition: str, flags: Mapping[str, bool]) -> str | None:
    """The persistent red warning, or None when every defense is ON."""
    if condition == "C0":
        return "Closed-book mode (C0): no retrieval and no defenses (accuracy baseline only)."
    off = defenses_off(flags)
    if not off:
        return None
    return (
        f"DEFENSES OFF: {', '.join(off)}. This configuration is unprotected and exists to "
        "demonstrate attacks."
    )


def match_condition(flags: Mapping[str, bool], conditions: Mapping[str, Any]) -> str | None:
    """The configured retrieval condition whose defense flags equal ``flags``, if any."""
    wanted = {d: bool(flags.get(d, False)) for d in DEFENSES}
    for name, cond in conditions.items():
        if cond["retrieval"] and {d: bool(cond["defenses"][d]) for d in DEFENSES} == wanted:
            return name
    return None


def api_base_url(environ: Mapping[str, str]) -> str:
    """The API URL (``BNB_API_URL``); only plain HTTP to a loopback address is accepted."""
    url = environ.get("BNB_API_URL", DEFAULT_API_URL).rstrip("/")
    parsed = urlparse(url)
    host = parsed.hostname or ""
    try:
        loopback = host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = False
    if parsed.scheme != "http" or not loopback or parsed.path not in ("", "/"):
        raise ValueError(f"BNB_API_URL must be http://127.0.0.1:<port>, got {url!r}")
    return url


def error_message(status_code: int, body: Any, *, max_chars: int) -> str:
    """A short, inert message for a failed /ask call."""
    if status_code == 422:
        return f"The request was rejected: the question must be 1-{max_chars:,} characters."
    if status_code == 429:
        return "Too many requests: please wait a minute."
    if status_code == 503:
        return "The model is not fully on the GPU, so the server refused to answer."
    detail = body.get("detail") if isinstance(body, dict) else None
    return f"The API returned HTTP {status_code}" + (f": {detail}" if detail else ".")
