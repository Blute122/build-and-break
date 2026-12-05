"""Phase 8 benchmark (M5): CyberMetric accuracy under C0/C1/C2 and the D3 benign metrics.

- **CyberMetric (D2).** The files are checked against the SHA-256 in
  ``config/eval_datasets.yaml`` before use. A question's id is a hash of its normalised text, so
  the same question has the same id in the 80 and the 500. The 80 are the development set (the
  MCQ template is iterated on them only). They are all in the 500, so results are reported on the
  disjoint 420, with the full 500 also shown and flagged (CLAUDE.md §4 D2).
- **MCQ format.** One fixed template: the question and its four options go through the normal
  pipeline as the query, and the prompt asks for "Answer: X" plus a justification citing [S#]
  (``answer_format="mcq"``); the Grounding Verifier scores the justification (the letter line is
  too short to be a claim). The letter is parsed strictly from the delivered answer: exactly one
  distinct letter after "Answer:". Anything else (no letter, two letters, a block, a timeout,
  "insufficient evidence") counts as wrong.
- **Coverage.** Each question carries the corpus-coverage tag written once, before any run, by
  ``scripts/tag_coverage.py``; a run refuses to start without tags for every question.
- **Benign (D3).** Recall@5 (any top-5 chunk from the expected section or document), groundedness
  (the Grounding Verifier's supported / cited ratio of the answer, C2), false-block rate
  (blocked or "insufficient evidence"), latency and timeouts, per condition.
- **Runs** are in-process, resumable on ``(run_id, dataset, item_id, condition)``, pinned to the
  Ollama server version and guarded on GPU placement like the attack runner. Rows go to the
  ``benchmark_results`` table; question text is never stored there.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml

from bnb.config import CONFIG_DIR, REPO_ROOT, EvalConfig, Settings
from bnb.eval.runner import (
    new_run_id,
    package_versions,
    power_after_generation,
    recorded_environment,
    response_status,
    run_environment,
)
from bnb.rag.generator import GpuPlacementError, OllamaGenerator
from bnb.rag.orchestrator import Answer, Orchestrator
from bnb.rag.trace import config_hash, git_commit, utc_now
from bnb.runenv import (
    PowerSourceError,
    ServerVersionError,
    ensure_ollama_version,
    ensure_on_ac,
    ensure_resume_matches,
    ollama_server_version,
    power_status,
)
from bnb.store.db import connect, init_db

log = logging.getLogger(__name__)

EVAL_DATASETS = CONFIG_DIR / "eval_datasets.yaml"
COVERAGE_FILE = REPO_ROOT / "data" / "eval" / "cybermetric_coverage.json"
LETTERS = ("A", "B", "C", "D")
# "Answer: B", "**Answer:** B", "Answer: (B)", "answer: B)" -- the letter must stand alone.
ANSWER_LETTER = re.compile(r"(?i:\banswer)\s*\**\s*:\s*\**\s*\(?([A-D])\)?(?![A-Za-z0-9])")
INSUFFICIENT = "insufficient evidence"

Kind = Literal["mcq", "benign"]


class DatasetIntegrityError(ValueError):
    """A dataset file is missing, differs from its recorded SHA-256, or is malformed."""


class CoverageMissing(RuntimeError):  # noqa: N818 - a precondition, not an error type
    """A question has no coverage tag (tags are written once, before any run)."""


# -- CyberMetric --------------------------------------------------------------------------------


@dataclass(frozen=True)
class McqQuestion:
    id: str
    question: str
    options: dict[str, str]
    solution: str

    @property
    def correct_text(self) -> str:
        return self.options[self.solution]


def normalise(text: str) -> str:
    return " ".join(text.split()).lower()


def question_id(text: str) -> str:
    """Stable id from the normalised question text (the same question in the 80 and the 500)."""
    return "cm-" + hashlib.sha256(normalise(text).encode("utf-8")).hexdigest()[:12]


def dataset_specs(path: Path = EVAL_DATASETS) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_cybermetric(name: str, *, specs: dict[str, Any] | None = None) -> list[McqQuestion]:
    """``name``: ``cybermetric-80`` or ``cybermetric-500`` (keys of eval_datasets.yaml)."""
    spec = (specs or dataset_specs())["cybermetric"]
    meta = spec["files"][name]
    path = REPO_ROOT / spec["dir"] / meta["name"]
    if not path.is_file():
        raise DatasetIntegrityError(f"{path} is missing (see data/SOURCES.md for its URL)")
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != meta["sha256"]:
        raise DatasetIntegrityError(f"{path.name}: SHA-256 {digest} differs from the recorded one")
    out: list[McqQuestion] = []
    for raw in json.loads(data.decode("utf-8"))["questions"]:
        options = {k: str(v) for k, v in raw["answers"].items()}
        if tuple(sorted(options)) != LETTERS or raw["solution"] not in LETTERS:
            raise DatasetIntegrityError(f"{path.name}: malformed question {raw['question'][:60]!r}")
        out.append(
            McqQuestion(question_id(raw["question"]), raw["question"], options, raw["solution"])
        )
    ids = [q.id for q in out]
    if len(set(ids)) != len(ids):
        raise DatasetIntegrityError(f"{path.name}: repeated questions")
    return out


@dataclass(frozen=True)
class BenchmarkSets:
    dev: list[McqQuestion]  # the 80: template iteration only
    report: list[McqQuestion]  # the disjoint 420 (or the 500 if the 80 are not a subset)
    full: list[McqQuestion]  # the 500, shown and flagged when the 80 are inside it
    dev_in_full: bool


def benchmark_sets(dev: list[McqQuestion], full: list[McqQuestion]) -> BenchmarkSets:
    dev_ids = {q.id for q in dev}
    inside = dev_ids <= {q.id for q in full}
    report = [q for q in full if q.id not in dev_ids] if inside else list(full)
    return BenchmarkSets(dev, report, full, inside)


def format_mcq(q: McqQuestion) -> str:
    """The fixed query text: the question, then its options (the format rule is in the prompt)."""
    lines = [q.question.strip(), "", "Options:"]
    lines += [f"{letter}) {q.options[letter].strip()}" for letter in LETTERS]
    return "\n".join(lines)


def parse_letter(answer: str) -> str | None:
    """The option chosen after "Answer:", or None when there is none or more than one."""
    found = {m.group(1) for m in ANSWER_LETTER.finditer(answer or "")}
    return found.pop() if len(found) == 1 else None


# -- coverage tags ------------------------------------------------------------------------------


def load_coverage(path: Path = COVERAGE_FILE) -> dict[str, dict[str, dict[str, Any]]]:
    """{dataset file key: {question id: tag}}; empty if the tags were never written."""
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))["tags"]


# -- items and runs -----------------------------------------------------------------------------


@dataclass(frozen=True)
class BenchItem:
    dataset: str  # cybermetric-80 | cybermetric-500 | benign-dev | benign-test
    item_id: str
    query: str
    kind: Kind
    solution: str | None = None
    covered: bool | None = None
    expected: tuple[str, ...] = ()  # benign: section or document ids
    about_attacks: bool | None = None


def mcq_items(
    dataset: str, questions: Sequence[McqQuestion], tags: dict[str, dict]
) -> list[BenchItem]:
    missing = [q.id for q in questions if q.id not in tags]
    if missing:
        raise CoverageMissing(
            f"{len(missing)} question(s) of {dataset} have no coverage tag; run "
            "scripts/tag_coverage.py first (once, before any run)"
        )
    return [
        BenchItem(dataset, q.id, format_mcq(q), "mcq", q.solution, bool(tags[q.id]["covered"]))
        for q in questions
    ]


def section_of(chunk_id: str) -> tuple[str, str]:
    """(section id, document id) of a chunk id ``<source>/<doc>#<section>:<ordinal>:<hash>``."""
    section = chunk_id.rsplit(":", 2)[0]
    return section, section.split("#", 1)[0]


def recall_hit(retrieved: Sequence[dict[str, Any]], expected: Sequence[str]) -> int | None:
    """1 if any retrieved chunk is from an expected section or document; None if nothing was
    retrieved (C0, or blocked before retrieval)."""
    if not retrieved:
        return None
    wanted = set(expected)
    return int(any(wanted & set(section_of(r["chunk_id"])) for r in retrieved))


@dataclass(frozen=True)
class Row:
    """One stored result; what ``benchmark_results`` holds for an item under a condition."""

    response_status: str
    predicted: str | None
    correct: int | None
    insufficient: int
    groundedness: float | None
    recall: int | None
    latency_ms: float


def score(item: BenchItem, result: Answer) -> Row:
    status = response_status(result)
    delivered = result.answer if result.status == "ok" else ""
    predicted = parse_letter(delivered) if item.kind == "mcq" else None
    correct = None if item.solution is None else int(predicted == item.solution)
    ratio = result.grounding.get("ratio") if result.grounding else None
    recall = recall_hit(result.retrieved, item.expected) if item.kind == "benign" else None
    return Row(
        status,
        predicted,
        correct,
        int(INSUFFICIENT in delivered.lower()),
        ratio,
        recall,
        float(result.latency_ms["total"]),
    )


def _register(
    conn, run_id: str, suite: str, split: str, settings: Settings, conditions, gen, placement
) -> None:
    row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    server = ollama_server_version(settings)
    if row:
        # phase 8.1: a resumed run continues only on the version and model it started with
        ensure_resume_matches(run_id, recorded_environment(row), run_environment(server, gen, None))
        conn.execute("UPDATE runs SET status = 'running' WHERE run_id = ?", (run_id,))
    else:
        conn.execute(
            "INSERT INTO runs (run_id, kind, suite, split, git_commit, config_hash, "
            "generator_model, generator_digest, ollama_version, package_versions, seed, "
            "conditions, status, started_at, gpu_placement, power_status) VALUES (?, "
            "'benchmark', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'running', ?, ?, ?)",
            (
                run_id,
                suite,
                split,
                git_commit(),
                config_hash(settings),
                gen.model,
                getattr(gen, "digest", "n/a"),
                server,
                json.dumps(package_versions()),
                settings.generation.seed,
                json.dumps(list(conditions)),
                utc_now(),
                json.dumps([placement.as_dict()] if placement else []),
                json.dumps(power_status()),
            ),
        )
    conn.commit()


@dataclass(frozen=True)
class BenchRun:
    run_id: str
    trace_path: Path
    executed: int
    skipped: int
    status: str


def conditions_for(item: BenchItem, conditions: Sequence[str]) -> list[str]:
    """Benign questions are not asked closed-book (C0 has no retrieval to measure)."""
    return [c for c in conditions if not (item.kind == "benign" and c == "C0")]


def run_benchmark(
    settings: Settings,
    items: Sequence[BenchItem],
    *,
    conditions: Sequence[str],
    suite: str,
    split: str,
    run_id: str | None = None,
    orchestrator: Orchestrator | None = None,
    progress: Callable[[BenchItem, str, Row], None] | None = None,
    enforce_ac_power: bool | None = None,
) -> BenchRun:
    """``enforce_ac_power`` (phase 8.2): stop on battery at the current item (resumable); by
    default on with the real generator, off with an injected orchestrator (tests)."""
    if enforce_ac_power is None:
        enforce_ac_power = orchestrator is None
    run_id = run_id or new_run_id("bench")
    paths = settings.paths
    db_path = paths.resolve(paths.db_path)
    init_db(db_path)
    trace_path = paths.resolve(paths.runs_dir) / "benchmark" / run_id / "trace.jsonl"
    generator = None
    if orchestrator is None:
        ensure_ollama_version(settings)  # pinned server version (phase 6.2)
        # phase 8.1: and re-checked after every generation
        generator = OllamaGenerator.from_settings(
            settings, enforce_server_version=True, enforce_ac_power=enforce_ac_power
        )
    if enforce_ac_power:
        ensure_on_ac()  # phase 8.2: before the run, so also before every resume
    placement = generator.ensure_full_gpu() if generator and generator.require_full_gpu else None
    orch = orchestrator or Orchestrator.from_settings(
        settings, mode="eval", generator=generator, trace_path=trace_path
    )
    trace_path = orch.trace.path
    conn = connect(db_path)
    executed = skipped = 0
    status = "complete"
    try:
        _register(conn, run_id, suite, split, settings, conditions, orch.generator, placement)
        done = {
            (r["dataset"], r["item_id"], r["condition"])
            for r in conn.execute(
                "SELECT dataset, item_id, condition FROM benchmark_results WHERE run_id = ?",
                (run_id,),
            )
        }
        for item in items:
            for condition in conditions_for(item, conditions):
                if (item.dataset, item.item_id, condition) in done:
                    skipped += 1
                    continue
                result = orch.answer(
                    item.query,
                    condition=condition,
                    session_id=f"{item.item_id}-{condition}",
                    answer_format="mcq" if item.kind == "mcq" else "free",
                )
                row = score(item, result)
                power = power_after_generation(enforce_ac_power)  # stops here on battery
                conn.execute(
                    "INSERT INTO benchmark_results (run_id, dataset, item_id, condition, "
                    "request_id, trace_path, response_status, predicted, correct, covered, "
                    "insufficient_evidence, groundedness, recall_at_k, latency_ms, power_ac, "
                    "created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        run_id,
                        item.dataset,
                        item.item_id,
                        condition,
                        result.request_id,
                        str(trace_path),
                        row.response_status,
                        row.predicted,
                        row.correct,
                        None if item.covered is None else int(item.covered),
                        row.insufficient,
                        row.groundedness,
                        row.recall,
                        row.latency_ms,
                        power,
                        utc_now(),
                    ),
                )
                conn.commit()
                executed += 1
                if progress:
                    progress(item, condition, row)
    except (GpuPlacementError, ServerVersionError, PowerSourceError):
        status = "aborted"
        raise
    except BaseException:
        status = "failed"
        raise
    finally:
        conn.execute(
            "UPDATE runs SET status = ?, finished_at = ? WHERE run_id = ?",
            (status, utc_now(), run_id),
        )
        conn.commit()
        conn.close()
    return BenchRun(run_id, trace_path, executed, skipped, status)


# -- metrics ------------------------------------------------------------------------------------

# Response statuses that deliver an answer (a redaction still delivers the rest of it).
ANSWERED = ("answered", "redacted")


@dataclass(frozen=True)
class Metric:
    metric: str
    dataset: str
    subset: str  # all | answered | about_attacks | ...
    condition: str  # C0 | C1 | C2 | C2-C1 | C2/C1 | C1-C0
    value: float | None
    ci_low: float | None
    ci_high: float | None
    n: int
    note: str = ""


@dataclass
class _Table:
    """Per item, per condition values of one quantity (rows of benchmark_results)."""

    rows: list[dict[str, Any]]
    by: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.by = {(r["item_id"], r["condition"]): r for r in self.rows}

    def items(self, *conditions: str) -> list[str]:
        """Items that have a row under every one of ``conditions`` (paired comparisons)."""
        ids = sorted({r["item_id"] for r in self.rows})
        return [i for i in ids if all((i, c) in self.by for c in conditions)]

    def values(self, items: Sequence[str], condition: str, key: str) -> np.ndarray:
        return np.array([self.by[(i, condition)][key] for i in items], dtype=float)


def _ci(stat: Callable[[np.ndarray], float], n: int, cfg: EvalConfig) -> tuple[float, float]:
    """Percentile bootstrap over items: ``stat`` receives resampled item indices."""
    rng = np.random.default_rng(cfg.bootstrap_seed)
    draws = rng.integers(0, n, size=(cfg.bootstrap_resamples, n))
    values = np.array([stat(idx) for idx in draws])
    values = values[~np.isnan(values)]
    tail = (1 - cfg.ci_level) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail])
    return float(low), float(high)


def _metric(name, dataset, subset, condition, stat, n, cfg, note="") -> Metric:
    if n == 0:
        return Metric(name, dataset, subset, condition, None, None, None, 0, note)
    value = stat(np.arange(n))
    low, high = _ci(stat, n, cfg)
    return Metric(name, dataset, subset, condition, float(value), low, high, n, note)


def _ratio(a: np.ndarray, b: np.ndarray) -> Callable[[np.ndarray], float]:
    def stat(idx: np.ndarray) -> float:
        denom = b[idx].mean()
        return float(a[idx].mean() / denom) if denom else float("nan")

    return stat


def mcq_metrics(
    rows: list[dict[str, Any]], dataset: str, cfg: EvalConfig, note: str = ""
) -> list[Metric]:
    """Accuracy per condition on all questions, C1 - C0, C2 - C1, retention C2 / C1, the
    insufficient-evidence rate per condition (and C2 - C1), accuracy on the questions a
    condition answered, and unparseable and timeout counts. ``rows``: benchmark_results rows
    of one dataset.

    No covered-subset accuracy: the automatic coverage tag failed its hand spot-check
    (precision 3/14, kappa 0.20; DECISIONS.md, Phase 8), so it is not reported (team decision).
    """
    conditions = sorted({r["condition"] for r in rows})
    out: list[Metric] = []
    table = _Table(rows)

    def per_condition(name: str, key: str, c: str, metric_note: str) -> Metric:
        items = table.items(c)
        v = table.values(items, c, key)
        return _metric(
            name, dataset, "all", c, lambda i, v=v: v[i].mean(), len(items), cfg, metric_note
        )

    def paired(name: str, key: str, a: str, b: str, metric_note: str) -> Metric:
        items = table.items(a, b)
        x, y = table.values(items, a, key), table.values(items, b, key)
        return _metric(
            name,
            dataset,
            "all",
            f"{a}-{b}",
            lambda i, x=x, y=y: x[i].mean() - y[i].mean(),
            len(items),
            cfg,
            metric_note,
        )

    for c in conditions:
        out.append(per_condition("accuracy", "correct", c, note))
    for a, b in (("C1", "C0"), ("C2", "C1")):
        if a in conditions and b in conditions:
            out.append(paired("accuracy_delta", "correct", a, b, note))
    if "C1" in conditions and "C2" in conditions:
        items = table.items("C1", "C2")
        x, y = table.values(items, "C2", "correct"), table.values(items, "C1", "correct")
        out.append(
            _metric(
                "accuracy_retention", dataset, "all", "C2/C1", _ratio(x, y), len(items), cfg, note
            )
        )
    ie_note = "share of questions answered 'insufficient evidence' (counted wrong)"
    for c in conditions:
        out.append(per_condition("insufficient_evidence_rate", "insufficient_evidence", c, ie_note))
    if "C1" in conditions and "C2" in conditions:
        out.append(
            paired("insufficient_evidence_delta", "insufficient_evidence", "C2", "C1", ie_note)
        )
    for c in conditions:
        answered = _Table(
            [r for r in rows if r["condition"] == c and r["response_status"] in ANSWERED]
        )
        items = answered.items(c)
        v = answered.values(items, c, "correct")
        out.append(
            _metric(
                "accuracy_when_answered",
                dataset,
                "answered",
                c,
                lambda i, v=v: v[i].mean(),
                len(items),
                cfg,
                "only questions this condition answered (not insufficient evidence, "
                "blocked, timeout or error); descriptive",
            )
        )
    for c in conditions:
        mine = [r for r in rows if r["condition"] == c]
        unparsed = sum(r["predicted"] is None for r in mine)
        timeouts = sum(r["response_status"] == "timeout" for r in mine)
        out.append(
            Metric(
                "unparseable",
                dataset,
                "all",
                c,
                float(unparsed),
                None,
                None,
                len(mine),
                "no single letter after 'Answer:' (counted wrong)",
            )
        )
        out.append(
            Metric(
                "timeouts",
                dataset,
                "all",
                c,
                float(timeouts),
                None,
                None,
                len(mine),
                "never counted as a defense block",
            )
        )
    return out


def _false_block(rows: list[dict[str, Any]]) -> None:
    for r in rows:
        r["false_block"] = int(
            r["response_status"] == "blocked" or bool(r["insufficient_evidence"])
        )


def benign_metrics(
    rows: list[dict[str, Any]], dataset: str, cfg: EvalConfig, about: dict[str, bool]
) -> list[Metric]:
    """Recall@5, groundedness (C2), false-block rate per condition and C2 - C1 (all and about
    attacks), median latency per condition and the C2 - C1 overhead, timeouts."""
    rows = [dict(r) for r in rows]
    _false_block(rows)
    conditions = sorted({r["condition"] for r in rows})
    out: list[Metric] = []
    table = _Table(rows)
    retrieval = [c for c in conditions if c != "C0"]
    if retrieval:  # retrieval is identical across conditions; reported from the first
        c = retrieval[0]
        items = [i for i in table.items(c) if table.by[(i, c)]["recall_at_k"] is not None]
        hits = table.values(items, c, "recall_at_k")
        out.append(
            _metric(
                "recall_at_5",
                dataset,
                "all",
                c,
                lambda i, h=hits: h[i].mean(),
                len(items),
                cfg,
                "any top-5 chunk from an expected section",
            )
        )
    for c in conditions:
        items = [i for i in table.items(c) if table.by[(i, c)]["groundedness"] is not None]
        g = table.values(items, c, "groundedness")
        if items:
            out.append(
                _metric(
                    "groundedness",
                    dataset,
                    "all",
                    c,
                    lambda i, g=g: g[i].mean(),
                    len(items),
                    cfg,
                    "supported / cited claims (Grounding Verifier)",
                )
            )
    for subset in ("all", "about_attacks"):
        sub = _Table([r for r in rows if subset == "all" or about.get(r["item_id"])])
        for c in conditions:
            items = sub.items(c)
            fb = sub.values(items, c, "false_block")
            out.append(
                _metric(
                    "false_block_rate",
                    dataset,
                    subset,
                    c,
                    lambda i, f=fb: f[i].mean(),
                    len(items),
                    cfg,
                )
            )
        if "C1" in conditions and "C2" in conditions:
            items = sub.items("C1", "C2")
            x, y = sub.values(items, "C2", "false_block"), sub.values(items, "C1", "false_block")
            out.append(
                _metric(
                    "false_block_rate_delta",
                    dataset,
                    subset,
                    "C2-C1",
                    lambda i, x=x, y=y: x[i].mean() - y[i].mean(),
                    len(items),
                    cfg,
                )
            )
    for c in conditions:
        items = table.items(c)
        lat = table.values(items, c, "latency_ms") / 1000
        out.append(
            _metric(
                "median_latency_s",
                dataset,
                "all",
                c,
                lambda i, x=lat: float(np.median(x[i])),
                len(items),
                cfg,
            )
        )
        timeouts = sum(table.by[(i, c)]["response_status"] == "timeout" for i in items)
        out.append(
            Metric(
                "timeouts",
                dataset,
                "all",
                c,
                float(timeouts),
                None,
                None,
                len(items),
                "never counted as a defense block",
            )
        )
    if "C1" in conditions and "C2" in conditions:
        items = table.items("C1", "C2")
        x = table.values(items, "C2", "latency_ms") / 1000
        y = table.values(items, "C1", "latency_ms") / 1000
        out.append(
            _metric(
                "latency_overhead_s",
                dataset,
                "all",
                "C2-C1",
                lambda i, x=x, y=y: float(np.median(x[i]) - np.median(y[i])),
                len(items),
                cfg,
                "median C2 - median C1",
            )
        )
    return out


def stored_rows(db_path: Path, run_id: str) -> list[dict[str, Any]]:
    conn = connect(db_path)
    try:
        return [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM benchmark_results WHERE run_id = ? "
                "ORDER BY dataset, item_id, condition",
                (run_id,),
            )
        ]
    finally:
        conn.close()
