"""Pure rendering helpers for the chat UI (LLM05 mitigation, CLAUDE.md §7.6).

Untrusted text (the model's answer, the user's question, verdict reasons, and corpus metadata such
as a Tier 2 document's title) is never given to a markdown or HTML renderer. The app shows it
with ``st.text``, which displays it verbatim: no markdown, no HTML, no linkification. So
``<script>``, ``![x](url)``, ``[t](url)`` and bare URLs all stay literal text, and what a reader
copies is exactly what the model wrote, with no characters added or removed (phase 3.1; the
browser test ``tests/ui/test_browser_render.py`` checks both).

The only markdown the app renders is its own: fixed headings, and an "official source" link per
citation whose target is an ``https://`` URL from our chunk metadata.
Nothing here imports pipeline internals: the UI talks to the API over HTTP only.
"""

from __future__ import annotations

import ipaddress
from collections.abc import Mapping
from typing import Any
from urllib.parse import quote, urlparse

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
LINK_TEXT = "official source"


def safe_url(url: str) -> str | None:
    """An https URL percent-encoded for use as a markdown link target, else None."""
    parsed = urlparse(url or "")
    if parsed.scheme != "https" or not parsed.netloc:
        return None
    return quote(url, safe=URL_SAFE).replace("(", "%28").replace(")", "%29")


def citation_text(citation: Mapping[str, Any]) -> str:
    """The citation's description, from our metadata, shown verbatim with ``st.text``."""
    c = {k: str(citation.get(k, "")) for k in ("label", "title", "section", "source_id", "tier")}
    return f"{c['label']} {c['title']} - {c['section']} ({c['source_id']}, {c['tier']})"


def citation_link(citation: Mapping[str, Any]) -> str | None:
    """Markdown for the citation's link: fixed link text, a validated https target, or None."""
    url = safe_url(str(citation.get("url", "")))
    return f"[{LINK_TEXT}]({url})" if url else None


def verdict_badge(verdict: Mapping[str, Any]) -> tuple[str, str, str]:
    """(badge label, badge colour, reason shown verbatim with ``st.text``) for one verdict."""
    decision = str(verdict.get("decision", "unknown"))
    component = str(verdict.get("component", "defense"))
    score = verdict.get("score")
    label = f"{component}: {decision}" + (f" ({score:.2f})" if isinstance(score, float) else "")
    reason = " - ".join(str(verdict.get(k)) for k in ("reason", "evidence") if verdict.get(k))
    return label, BADGE_COLORS.get(decision, "gray"), reason


def grounding_summary(grounding: Mapping[str, Any]) -> str | None:
    """One line for the verdict panel (shown with ``st.text``), or None if the verifier was off."""
    if not grounding:
        return None
    ratio = grounding.get("ratio")
    tau = grounding.get("tau_g")
    noun = "cited claims" if grounding.get("cited_only") else "claims"
    uncited = int(grounding.get("uncited") or 0)
    if ratio is None:
        head = "Groundedness: nothing to verify"
    elif grounding.get("cited_only") and not grounding.get("total"):
        head = "Groundedness: no cited claims (ungrounded)"
    else:
        head = (
            f"Groundedness: {grounding.get('supported')}/{grounding.get('total')} {noun} "
            f"supported ({ratio:.2f}; tau_g {tau})"
        )
    if uncited:
        head += f"; {uncited} uncited not counted"
    if grounding.get("pruned"):
        head += f"; {grounding['pruned']} unsupported claim(s) removed from the answer"
    attempts = int(grounding.get("attempts", 1))
    tail = ""
    if grounding.get("fallback"):
        tail = f"; failed after {attempts} attempts, so the answer is 'insufficient evidence'"
    elif attempts > 1:
        tail = f"; passed after regeneration ({attempts} attempts)"
    return head + tail


def claim_lines(grounding: Mapping[str, Any]) -> list[str]:
    """Per-claim support for the expander, each shown verbatim with ``st.text``. Claim text is
    model text; the API withholds it (None) whenever it is not exactly the delivered answer."""
    lines = []
    for i, claim in enumerate(grounding.get("claims", []), start=1):
        if claim.get("removed"):
            mark = "REMOVED"
        elif claim.get("reason") == "uncited" and grounding.get("cited_only"):
            mark = "not counted"
        else:
            mark = "supported" if claim.get("supported") else "UNSUPPORTED"
        score = claim.get("entailment")
        entail = f"entailment {score:.2f}" if isinstance(score, float) else str(claim.get("reason"))
        cites = ", ".join(claim.get("labels", [])) or "no citation"
        text = claim.get("text")
        shown = text if text is not None else "(claim text withheld: not the delivered answer)"
        lines.append(f"{i}. [{mark}] {entail}; cites {cites}: {shown}")
    return lines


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
