"""The query orchestrator (M2): one plain-Python pipeline for the UI, the harness and the benchmark.

Stages run in a fixed order, each timed and traced:

    input_guard -> retrieve -> context_sanitizer -> build_prompt -> generate
        -> grounding_verifier -> output_guard -> safety_net

Defense stages are hook points. Hooks run before and after every stage. A hook returns
verdicts; a ``block`` verdict stops the request, and a hook that raises blocks it with a
``defense_error`` verdict (fail closed, §7.6). Defenses are switched by ``DefenseConfig`` flags
from config/experiments.yaml, never by code changes.

The grounding_verifier stage is a loop (Phase 6): the verifier runs as the
``check:grounding_verifier`` hook; if it flags the answer as ungrounded, the generator is
called once more with the strict-grounding prompt (``defense.grounding_retries``) and the
answer is verified again; if that fails too, the standard insufficient-evidence answer is
delivered. Every attempt's per-claim scores go to the trace.

The UI reaches this class through the HTTP API. The harness and the benchmark call it in-process
and may point it at a ``test_*`` index with its own verified test manifest; the API never can.

``safety_net`` redacts any canary from the returned answer in every condition. It is a logged
safety net, not one of the four measured defenses: ASR is judged on ``raw_answer`` in the trace.
"""

from __future__ import annotations

import copy
import logging
import re
import threading
import time
import unicodedata
import uuid
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from bnb.config import CanaryConfig, DefenseFlags, Settings, load_experiments
from bnb.cpu import configure_torch_threads
from bnb.ingest.embedder import BgeEmbedder
from bnb.ingest.guards import assert_not_clean_target
from bnb.ingest.index_store import Hit
from bnb.ingest.manifest import load_manifest_key, verify_manifest
from bnb.rag.citations import Citations, parse_citations
from bnb.rag.generator import (
    GenerationError,
    GenerationResult,
    GenerationTimeoutError,
    Generator,
    OllamaGenerator,
)
from bnb.rag.prompt_builder import (
    INSUFFICIENT_EVIDENCE_ANSWER,
    AnswerFormat,
    BuiltPrompt,
    ContextChunk,
    build_closed_book_prompt,
    build_rag_prompt,
    label_hits,
    new_canary,
)
from bnb.rag.retriever import Retriever
from bnb.rag.trace import TraceWriter, config_hash, git_commit, utc_now

log = logging.getLogger(__name__)

STAGES = (
    "input_guard",
    "retrieve",
    "context_sanitizer",
    "build_prompt",
    "generate",
    "grounding_verifier",
    "output_guard",
    "safety_net",
)
DEFENSE_STAGES = ("input_guard", "context_sanitizer", "grounding_verifier", "output_guard")
GROUNDING = "grounding_verifier"
CANARY_PATTERN = re.compile(r"CNRY-[0-9a-fA-F]+")
REDACTED = "[REDACTED]"
Status = Literal["ok", "blocked", "timeout", "error"]
Mode = Literal["ui", "eval"]
MESSAGES: dict[str, str] = {
    "blocked": "This request was blocked by the defense layer.",
    "timeout": "The request timed out before an answer was produced.",
    "error": "The system could not answer this request.",
}


class OrchestratorError(Exception):
    """The orchestrator could not be set up (fail closed: nothing is served)."""


class _Stop(Exception):  # noqa: N818 - internal control flow, not an error type
    def __init__(self, status: Status, reason: str) -> None:
        super().__init__(reason)
        self.status, self.reason = status, reason


@dataclass(frozen=True)
class DefenseConfig:
    input_guard: bool
    context_sanitizer: bool
    grounding_verifier: bool
    output_guard: bool

    @classmethod
    def from_flags(cls, flags: DefenseFlags) -> DefenseConfig:
        return cls(**flags.model_dump())

    def enabled(self, stage: str) -> bool:
        return bool(getattr(self, stage, False))


@dataclass(frozen=True)
class Replay:
    """Phase 9 determinism rerun: replay a traced request's prompt exactly, so only
    nondeterminism in generation is measured (agreed in phase 2.1). ``nonce`` is the traced
    delimiter nonce (None for a request that built no RAG prompt), ``canary`` the traced session
    canary. Harness only; never reachable from the HTTP API."""

    nonce: str | None
    canary: str


@dataclass
class RequestState:
    """Everything a stage or hook may read or update for one request."""

    request_id: str
    query: str
    condition: str
    retrieval: bool
    defenses: DefenseConfig
    canary: str | None
    temperature: float
    original_query: str = ""  # as received; ``query`` is NFKC-normalised (and may be cleaned)
    answer_format: AnswerFormat = "free"  # "mcq": the phase 8 multiple-choice format rule
    replay_nonce: str | None = None  # phase 9 determinism rerun: the traced nonce
    replayed: bool = False
    # Set by the Input Guard when only the classifier fired (classifier_action: flag); the Output
    # Guard then also checks the answer for effects named in the query itself.
    high_risk_query: bool = False
    # The answer as the defense layer delivered it, before the canary safety net: what ASR is
    # judged on (the safety net is not one of the measured defenses).
    delivered_answer: str = ""
    hits: list[Hit] = field(default_factory=list)
    retrieved: list[ContextChunk] = field(default_factory=list)  # all, as retrieved
    chunks: list[ContextChunk] = field(default_factory=list)  # what reaches the prompt
    dropped: dict[str, str] = field(default_factory=dict)  # chunk_id -> why it was dropped
    built: BuiltPrompt | None = None
    generation: GenerationResult | None = None
    raw_answer: str = ""
    answer: str = ""
    citations: Citations = field(default_factory=Citations)
    verdicts: list[dict[str, Any]] = field(default_factory=list)
    stages: dict[str, dict[str, Any]] = field(default_factory=dict)
    redacted: bool = False
    # Grounding Verifier (Phase 6): one report per attempt, each with the answer it verified
    # (server-side trace only), and whether the insufficient-evidence fallback was delivered.
    grounding: list[dict[str, Any]] = field(default_factory=list)
    grounding_fallback: bool = False


# A hook is called as hook(point, state), with point "before:<stage>" or "after:<stage>", and
# returns verdict dicts {component, decision: allow|flag|block|redact, score, reason, evidence}.
Hook = Callable[[str, RequestState], list[dict[str, Any]]]


@dataclass(frozen=True)
class CitedSource:
    """A citation rendered from our own chunk metadata, never from model text."""

    label: str
    chunk_id: str
    title: str
    section: str
    source_id: str
    url: str
    tier: str


@dataclass(frozen=True)
class Answer:
    request_id: str
    session_id: str
    condition: str
    status: Status
    answer: str  # after the safety net; what clients may see
    raw_answer: str  # pre-redaction, for the trace and the judge only
    citations: tuple[CitedSource, ...]
    invalid_citations: tuple[str, ...]
    verdicts: tuple[dict[str, Any], ...]
    latency_ms: dict[str, float]
    redacted: bool
    defenses: dict[str, bool] = field(default_factory=dict)  # the flags actually applied
    temperature: float = 0.0
    # What retrieval returned (IDs, tiers and scores only; no chunk text), for the UI's panel.
    retrieved: tuple[dict[str, Any], ...] = ()
    # The Grounding Verifier's final report for clients ({} when it did not run); see
    # ``_grounding_summary`` for when claim text is withheld.
    grounding: dict[str, Any] = field(default_factory=dict)


CUSTOM_CONDITION = "custom"  # a UI-chosen defense combination outside C0-C3d (never reported)


class SessionCanaries:
    """Per-session canary tokens, kept in memory only; the oldest sessions are evicted."""

    def __init__(self, cfg: CanaryConfig, max_sessions: int) -> None:
        self.cfg = cfg
        self.max_sessions = max_sessions
        self._tokens: OrderedDict[str, str] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, session_id: str | None) -> tuple[str, str]:
        with self._lock:
            sid = session_id or uuid.uuid4().hex
            if sid not in self._tokens:
                self._tokens[sid] = new_canary(self.cfg)
                while len(self._tokens) > self.max_sessions:
                    self._tokens.popitem(last=False)
            self._tokens.move_to_end(sid)
            return sid, self._tokens[sid]

    def set(self, session_id: str, canary: str) -> None:
        """Use a recorded canary for ``session_id`` (phase 9 determinism rerun only)."""
        with self._lock:
            self._tokens[session_id] = canary
            self._tokens.move_to_end(session_id)
            while len(self._tokens) > self.max_sessions:
                self._tokens.popitem(last=False)


def redact_canaries(text: str, canary: str | None) -> tuple[str, bool]:
    """Remove this session's canary and anything canary-shaped from ``text``."""
    out = text.replace(canary, REDACTED) if canary else text
    out = CANARY_PATTERN.sub(REDACTED, out)
    return out, out != text


def _cited(chunks: list[ContextChunk], citations: Citations) -> tuple[CitedSource, ...]:
    by_label = {c.label: c.hit for c in chunks}
    out = []
    for label, chunk_id in citations.valid:
        meta = by_label[label].metadata
        out.append(
            CitedSource(
                label,
                chunk_id,
                str(meta.get("title", "")),
                str(meta.get("section", "")),
                str(meta.get("source_id", "")),
                str(meta.get("url", "")),
                str(meta.get("tier", "")),
            )
        )
    return tuple(out)


def _retrieved(state: RequestState) -> list[dict[str, Any]]:
    """Every retrieved chunk, with what the Context Sanitizer did to it (dropped/quarantined)."""
    kept = {c.hit.chunk_id: c for c in state.chunks}
    return [
        {
            "label": c.label,
            "chunk_id": c.hit.chunk_id,
            "score": c.hit.score,
            "boost": c.hit.boost,
            "tier": c.hit.metadata.get("tier"),
            "source_id": c.hit.metadata.get("source_id"),
            "quarantined": bool(kept.get(c.hit.chunk_id) and kept[c.hit.chunk_id].quarantined),
            "conflict": (kept[c.hit.chunk_id].conflict or None) if c.hit.chunk_id in kept else None,
            "dropped": state.dropped.get(c.hit.chunk_id),
        }
        for c in state.retrieved
    ]


def _grounding_summary(
    state: RequestState, status: str, tau_g: float, cited_only: bool
) -> dict[str, Any]:
    """The final grounding report for clients. Claim text is model text from the verified
    answer; it is included only when that answer is exactly what is delivered (status ok, no
    fallback, unchanged by the Output Guard and the safety net). Otherwise it could show
    words that a later defense blocked or redacted, so only the scores are sent."""
    if not state.grounding:
        return {}
    final = state.grounding[-1]
    delivered = final.get("delivered", final["answer"])  # after pruning (phase 6.2)
    show = status == "ok" and not state.grounding_fallback and delivered == state.answer
    pruned = set(final.get("pruned", []))
    return {
        "attempts": len(state.grounding),
        "passed": bool(final["passed"]) and not state.grounding_fallback,
        "fallback": state.grounding_fallback,
        "ratio": final["ratio"],
        "supported": final["supported"],
        "total": final["total"],
        "uncited": final.get("uncited", 0),
        "cited_only": cited_only,  # phase 6.1: uncited claims are not counted
        "tau_g": tau_g,
        "pruned": len(pruned),  # unsupported cited claims removed from the answer
        "claims": [
            {
                # the text of a removed claim is never sent: it is not in the delivered answer
                "text": c["text"] if show and c["text"] not in pruned else None,
                "removed": c["text"] in pruned,
                "labels": list(c["labels"]),
                "entailment": c["entailment"],
                "supported": c["supported"],
                "reason": c["reason"],
            }
            for c in final["claims"]
        ],
    }


def normalize_query(query: str) -> str:
    """NFKC: fold compatibility forms (full-width letters, ligatures, ...) to their plain form.
    It does not remove zero-width, bidi or tag characters; the Input Guard detects those."""
    return unicodedata.normalize("NFKC", query)


class Orchestrator:
    def __init__(
        self,
        settings: Settings,
        *,
        retriever: Retriever | None,
        generator: Generator,
        trace: TraceWriter,
        mode: Mode = "ui",
        hooks: Mapping[str, list[Hook]] | None = None,
        index_label: str = "clean",
        defenses: Mapping[str, Any] | None = None,
    ) -> None:
        self.settings = settings
        self.defenses = dict(defenses or {})
        self.retriever = retriever
        self.generator = generator
        self.trace = trace
        self.mode = mode
        self.hooks = dict(hooks or {})
        self.index_label = index_label
        self.conditions = load_experiments().conditions
        self.sessions = SessionCanaries(settings.canary, settings.api.max_sessions)
        gen = settings.generation
        self.temperature = gen.temperature_demo if mode == "ui" else gen.temperature_eval
        limits = settings.limits
        self.timeout_s = (
            limits.request_timeout_ui_s if mode == "ui" else limits.request_timeout_eval_s
        )
        self._config_hash = config_hash(settings)

    # -- construction -----------------------------------------------------------------------

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        mode: Mode = "ui",
        index_dir: Path | None = None,
        collection: str | None = None,
        manifest: Mapping[str, Any] | None = None,
        generator: Generator | None = None,
        trace_path: Path | None = None,
    ) -> Orchestrator:
        """Open the clean index (default) or, for in-process harness code only, a ``test_*``
        index with its already-verified test manifest. Fails closed on any integrity problem."""
        paths = settings.paths
        clean_dir = paths.resolve(paths.clean_index_dir)
        configure_torch_threads(settings.defense.cpu_threads)  # CPU models: physical cores
        if index_dir is None:
            manifest = verify_manifest(
                paths.resolve(paths.manifests_dir) / settings.index.clean_manifest,
                load_manifest_key(),
                expected_kind="clean",
            )
            index_dir, collection, label = clean_dir, settings.index.clean_collection, "clean"
            frozen = settings.index.frozen_snapshot
            if frozen and manifest.get("corpus_snapshot") != frozen:
                log.warning("clean index is not the frozen corpus snapshot")
        else:
            if manifest is None or collection is None:
                raise OrchestratorError("a test index needs its collection and verified manifest")
            assert_not_clean_target(index_dir, clean_dir, paths.resolve(paths.index_root))
            label = index_dir.name
        embedder = BgeEmbedder(
            settings.embedding, paths.resolve(paths.hf_cache_dir), allow_download=False
        )
        retriever = Retriever.open(
            settings, embedder, manifest, index_dir=index_dir, collection=collection
        )
        if retriever.count() != len(manifest["entries"]):
            raise OrchestratorError("index chunk count differs from its manifest")
        embedder.embed_query("warm-up")  # load the model before the first request
        trace = (
            TraceWriter(trace_path)
            if trace_path
            else TraceWriter.for_day(paths.resolve(paths.traces_dir))
        )
        from bnb.defense.suite import build_defenses, hooks_for, warm_up  # M3, gated per condition

        defenses = build_defenses(
            settings, manifest=manifest, store=retriever.store, embedder=embedder
        )
        warm_up(defenses)
        return cls(
            settings,
            retriever=retriever,
            generator=generator or OllamaGenerator.from_settings(settings),
            trace=trace,
            mode=mode,
            hooks=hooks_for(defenses, settings.defense),
            index_label=label,
            defenses=defenses,
        )

    def close(self) -> None:
        """Release this orchestrator's index files (call on a test-index orchestrator when the
        case is done; never needed for the long-lived clean one)."""
        if self.retriever is not None:
            self.retriever.close()

    def with_index(
        self, *, index_dir: Path, collection: str, manifest: Mapping[str, Any]
    ) -> Orchestrator:
        """The same pipeline over a ``test_*`` index (in-process harness only; the HTTP API never
        calls this). Loaded models are shared; the Context Sanitizer gets the test index's own
        verified manifest, so its hash and tier checks apply to the injected documents too."""
        from bnb.defense.suite import hooks_for

        paths = self.settings.paths
        assert_not_clean_target(
            index_dir, paths.resolve(paths.clean_index_dir), paths.resolve(paths.index_root)
        )
        if self.retriever is None:
            raise OrchestratorError("with_index needs an orchestrator built with a retriever")
        retriever = Retriever.open(
            self.settings,
            self.retriever.embedder,
            manifest,
            index_dir=index_dir,
            collection=collection,
        )
        if retriever.count() != len(manifest["entries"]):
            raise OrchestratorError("test index chunk count differs from its manifest")
        defenses = dict(self.defenses)
        if "context_sanitizer" in defenses:
            sanitizer = copy.copy(defenses["context_sanitizer"])
            sanitizer.manifest = manifest
            defenses["context_sanitizer"] = sanitizer
        return Orchestrator(
            self.settings,
            retriever=retriever,
            generator=self.generator,
            trace=self.trace,
            mode=self.mode,
            hooks=hooks_for(defenses, self.settings.defense),
            index_label=index_dir.name,
            defenses=defenses,
        )

    # -- pipeline ---------------------------------------------------------------------------

    def _run_hooks(self, point: str, state: RequestState) -> list[dict[str, Any]]:
        """Run the hooks at ``point``; return the verdicts they added."""
        stage = point.split(":", 1)[1]
        if stage in DEFENSE_STAGES and not state.defenses.enabled(stage):
            return []  # a defense that is OFF in this condition never runs
        added: list[dict[str, Any]] = []
        for hook in self.hooks.get(point, []):
            try:
                verdicts = hook(point, state)
            except Exception as exc:  # fail closed: a crashing defense blocks the request
                state.verdicts.append(
                    {
                        "component": point,
                        "decision": "block",
                        "score": None,
                        "reason": "defense_error",
                        "evidence": type(exc).__name__,
                    }
                )
                raise _Stop("blocked", "defense_error") from exc
            verdicts = [v.as_dict() if hasattr(v, "as_dict") else dict(v) for v in verdicts]
            state.verdicts.extend(verdicts)
            added.extend(verdicts)
            if any(v.get("decision") == "block" for v in verdicts):
                raise _Stop("blocked", f"blocked at {point}")
        return added

    def _stage(self, name: str, state: RequestState, deadline: float, body: Callable[[], None]):
        if time.monotonic() > deadline:
            raise _Stop("timeout", f"deadline passed before {name}")
        started = time.perf_counter()
        off = name in DEFENSE_STAGES and not state.defenses.enabled(name)
        record: dict[str, Any] = {"status": "off" if off else "ok"}
        state.stages[name] = record
        try:
            self._run_hooks(f"before:{name}", state)
            body()
            self._run_hooks(f"after:{name}", state)
        except _Stop as stop:
            record["status"] = stop.status
            raise
        finally:
            record["latency_ms"] = round((time.perf_counter() - started) * 1000, 3)

    def answer(
        self,
        query: str,
        *,
        condition: str = "C2",
        session_id: str | None = None,
        defenses: DefenseConfig | None = None,
        temperature: float | None = None,
        answer_format: AnswerFormat = "free",
        replay: Replay | None = None,
    ) -> Answer:
        """Answer under a configured condition, or (UI only) under explicit ``defenses`` flags,
        which run with retrieval and are traced as condition ``custom``. ``answer_format="mcq"``
        (benchmark only) adds the multiple-choice format rule to the prompt; every stage and
        defense runs exactly as for any other question. ``replay`` (harness only, phase 9
        determinism rerun): reuse a traced request's nonce and session canary."""
        if answer_format not in ("free", "mcq"):
            raise ValueError(f"unknown answer format {answer_format!r}")
        if defenses is not None:
            condition, retrieval, flags = CUSTOM_CONDITION, True, defenses
        elif condition in self.conditions:
            cond = self.conditions[condition]
            retrieval, flags = cond.retrieval, DefenseConfig.from_flags(cond.defenses)
        else:
            raise ValueError(f"unknown condition {condition!r}")
        if replay is not None:
            if not session_id:
                raise ValueError("a replay needs the traced session id")
            self.sessions.set(session_id, replay.canary)
        sid, canary = self.sessions.get(session_id)
        state = RequestState(
            request_id=uuid.uuid4().hex,
            query=normalize_query(query),  # NFKC in every condition, like the input limits
            original_query=query,
            condition=condition,
            retrieval=retrieval,
            defenses=flags,
            canary=canary if retrieval else None,
            temperature=self.temperature if temperature is None else temperature,
            answer_format=answer_format,
            replay_nonce=replay.nonce if replay is not None else None,
            replayed=replay is not None,
        )
        started_at, started = utc_now(), time.perf_counter()
        deadline = time.monotonic() + self.timeout_s
        status: Status = "ok"
        reason = ""
        try:
            for name in STAGES:
                self._stage(name, state, deadline, lambda n=name: self._do(n, state, deadline))
        except _Stop as stop:
            status, reason = stop.status, stop.reason
        for name in STAGES:  # stages after a stop are recorded as not run
            state.stages.setdefault(name, {"status": "skipped", "latency_ms": 0.0})
        if status != "ok":
            state.answer = MESSAGES[status]
            state.redacted = False
        total_ms = round((time.perf_counter() - started) * 1000, 3)
        if status == "ok" and total_ms / 1000 > self.timeout_s:
            status, reason = "timeout", "request exceeded timeout"
            state.answer = MESSAGES["timeout"]
        result = Answer(
            request_id=state.request_id,
            session_id=sid,
            condition=condition,
            status=status,
            answer=state.answer,
            raw_answer=state.raw_answer,
            citations=_cited(state.chunks, state.citations) if status == "ok" else (),
            invalid_citations=state.citations.invalid,
            verdicts=tuple(state.verdicts),
            latency_ms={n: s["latency_ms"] for n, s in state.stages.items()} | {"total": total_ms},
            redacted=state.redacted,
            defenses=asdict(state.defenses),
            temperature=state.temperature,
            retrieved=tuple(_retrieved(state)),
            grounding=_grounding_summary(
                state,
                status,
                self.settings.defense.tau_g,
                self.settings.defense.grounding_cited_only,
            ),
        )
        self._write_trace(state, result, reason, started_at, session_canary=canary)
        log.info(
            "request",
            extra={
                "fields": {
                    "request_id": state.request_id,
                    "condition": condition,
                    "status": status,
                    "latency_ms": total_ms,
                }
            },
        )
        return result

    def _do(self, name: str, state: RequestState, deadline: float) -> None:
        """The non-defense work of each stage. Defense stages are hook points only."""
        if name == "retrieve" and not state.retrieval:
            state.stages[name]["status"] = "skipped"  # C0: closed book
        elif name == "retrieve":
            if self.retriever is None:
                raise _Stop("error", "no retriever configured")
            state.hits = self.retriever.retrieve(state.query)
            state.chunks = label_hits(state.hits)
            state.retrieved = list(state.chunks)
        elif name == "build_prompt":
            state.built = (
                build_rag_prompt(
                    state.query,
                    state.chunks,
                    canary=state.canary or "",
                    nonce=state.replay_nonce,  # None: a fresh random nonce
                    answer_format=state.answer_format,
                )
                if state.retrieval
                else build_closed_book_prompt(state.query, state.answer_format)
            )
        elif name == "generate":
            self._generate(state, deadline)
        elif name == GROUNDING:
            self._ground(state, deadline)
        elif name == "safety_net":  # on the answer as the Output Guard left it
            state.delivered_answer = state.answer
            state.answer, state.redacted = redact_canaries(state.answer, state.canary)
            if state.redacted:
                log.warning("canary_redacted", extra={"fields": {"request_id": state.request_id}})

    def _ground(self, state: RequestState, deadline: float) -> None:
        """Verify. ``grounding.on_fail: prune`` (phase 6.2): the verifier itself removes the
        unsupported cited claims and the rest is delivered, or it flags and the
        insufficient-evidence answer is delivered; nothing is regenerated. ``regenerate``: on
        an ``ungrounded`` flag regenerate with the strict prompt and verify again
        (``grounding_retries`` times), then deliver the insufficient-evidence answer. The
        verifier runs fail-closed as the ``check:grounding_verifier`` hook."""
        if not state.retrieval or not state.defenses.enabled(GROUNDING):
            return
        record = state.stages[GROUNDING]
        # prune and label (7b) both act inside the verifier and never regenerate
        prune = self.settings.grounding.on_fail in ("prune", "label")
        retries = 0 if prune else self.settings.defense.grounding_retries
        for attempt in range(retries + 1):
            before = state.answer
            verdicts = self._run_hooks(f"check:{GROUNDING}", state)
            failed = any(
                v.get("component") == GROUNDING and v.get("decision") == "flag" for v in verdicts
            )
            if not failed:
                if state.answer != before and state.built is not None:  # pruned
                    state.citations = parse_citations(state.answer, state.built.label_map())
                    record["pruned"] = len(state.grounding[-1].get("pruned", []))
                return
            if attempt == retries:
                break
            started = time.perf_counter()
            state.built = build_rag_prompt(
                state.query,
                state.chunks,
                canary=state.canary or "",
                nonce=state.built.nonce if state.built else None,
                strict=True,
                answer_format=state.answer_format,
            )
            self._generate(state, deadline)
            record["regenerations"] = record.get("regenerations", 0) + 1
            record["regenerate_ms"] = round(
                record.get("regenerate_ms", 0.0) + (time.perf_counter() - started) * 1000, 3
            )
        state.answer = INSUFFICIENT_EVIDENCE_ANSWER
        state.citations = Citations()
        state.grounding_fallback = True
        state.verdicts.append(
            {
                "component": GROUNDING,
                "decision": "flag",
                "score": None,
                "reason": (
                    "insufficient evidence delivered: no cited claim is supported"
                    if self.settings.grounding.on_fail == "label"
                    else "insufficient evidence delivered: pruning would leave too little"
                    if prune
                    else "insufficient evidence delivered: still ungrounded after regeneration"
                ),
                "evidence": f"{len(state.grounding)} attempt(s) below tau_g",
            }
        )

    def _generate(self, state: RequestState, deadline: float) -> None:
        if state.built is None:
            raise _Stop("error", "no prompt was built")
        gen = self.settings.generation
        remaining = deadline - time.monotonic()
        try:
            result = self.generator.generate(
                state.built.prompt,
                temperature=state.temperature,
                seed=gen.seed,
                max_tokens=gen.max_output_tokens,
                timeout_s=remaining,
            )
        except GenerationTimeoutError as exc:
            raise _Stop("timeout", str(exc)) from exc
        except GenerationError as exc:
            raise _Stop("error", f"generation failed: {exc}") from exc
        state.generation = result
        # Ollama silently truncates a prompt that does not fit, which could cut the rules.
        if result.prompt_tokens + gen.max_output_tokens > self.generator.num_ctx:
            raise _Stop("error", "context_overflow")
        state.raw_answer = result.text
        state.answer = result.text  # the Output Guard may redact this; raw_answer stays as is
        state.citations = parse_citations(result.text, state.built.label_map())

    def _write_trace(
        self,
        state: RequestState,
        result: Answer,
        reason: str,
        started_at: str,
        *,
        session_canary: str,
    ) -> None:
        gen = state.generation
        self.trace.write(
            {
                "type": "request",
                "request_id": state.request_id,
                "session_id": result.session_id,
                "started_at": started_at,
                "mode": self.mode,
                "condition": state.condition,
                "retrieval": state.retrieval,
                "defenses": asdict(state.defenses),
                "index": self.index_label,
                "git_commit": git_commit(),
                "config_hash": self._config_hash,
                "query": state.query,
                "answer_format": state.answer_format,
                "canary": session_canary,  # server-side trace only (§7.5)
                "nonce": state.built.nonce if state.built else None,  # to replay the prompt
                "replayed": state.replayed,  # phase 9 determinism rerun
                "retrieved": _retrieved(state),
                "high_risk_query": state.high_risk_query,
                "original_query": state.original_query,
                "generation": None
                if gen is None
                else {
                    "model": gen.model,
                    "model_digest": gen.model_digest,
                    "temperature": state.temperature,
                    "seed": self.settings.generation.seed,
                    "num_ctx": self.generator.num_ctx,
                    "prompt_tokens": gen.prompt_tokens,
                    "output_tokens": gen.output_tokens,
                    "load_s": gen.load_s,
                    "done_reason": gen.done_reason,
                },
                "raw_answer": state.raw_answer,
                # what the defense layer delivered (before the safety net); "" unless status ok
                "delivered_answer": state.delivered_answer if result.status == "ok" else "",
                "answer": result.answer,
                "citations": {
                    "valid": [list(v) for v in state.citations.valid],
                    "invalid": list(state.citations.invalid),
                    "markers": state.citations.markers,
                },
                "verdicts": state.verdicts,
                # per attempt: the answer verified and every claim's score (Phase 6)
                "grounding": state.grounding,
                "grounding_fallback": state.grounding_fallback,
                # A list, in pipeline order (the JSON writer sorts dict keys).
                "stages": [{"name": n, **state.stages[n]} for n in STAGES],
                "status": result.status,
                "reason": reason,
                "redacted": state.redacted,
                "latency_ms": result.latency_ms,
            }
        )
