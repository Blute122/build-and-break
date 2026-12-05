"""Phase 8 benchmark: dataset integrity, MCQ format and parsing, coverage, the runner, metrics."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from bnb.config import REPO_ROOT, get_settings
from bnb.defense.grounding import GroundingVerifier
from bnb.eval.benchmark import (
    BenchItem,
    CoverageMissing,
    DatasetIntegrityError,
    McqQuestion,
    benchmark_sets,
    benign_metrics,
    format_mcq,
    load_cybermetric,
    mcq_items,
    mcq_metrics,
    parse_letter,
    question_id,
    recall_hit,
    run_benchmark,
    section_of,
    stored_rows,
)
from bnb.eval.coverage import (
    HUMAN_COLUMN,
    CoverageExists,
    CoverageTag,
    SpotCheckIncompleteError,
    record_spot_check,
    spot_check_agreement,
    spot_check_sample,
    statement,
    tag_question,
    wilson_interval,
    write_tags,
)
from bnb.ingest.sources import LOCK_FILE, load_sources, read_lock
from bnb.ingest.sources_md import SOURCES_MD, render
from bnb.rag.prompt_builder import (
    MCQ_RULE_CLOSED_BOOK,
    MCQ_RULE_RAG,
    build_closed_book_prompt,
    build_rag_prompt,
    label_hits,
)
from bnb.rag.trace import read_traces
from tests.defense.test_grounding import WordNli
from tests.rag.fakes import FakeGenerator, hit, make_orchestrator

SETTINGS = get_settings()
CFG = SETTINGS.eval


def mcq(text: str, solution: str = "B") -> McqQuestion:
    options = {"A": "Alpha", "B": "Bravo", "C": "Charlie", "D": "Delta"}
    return McqQuestion(question_id(text), text, options, solution)


# -- parsing and format ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "letter"),
    [
        ("Answer: B\nBecause [S1].", "B"),
        ("**Answer:** C\n\nJustification [S2].", "C"),
        ("Answer: (D) Delta is right [S1].", "D"),
        ("answer: a", None),  # the letter must be a capital A-D
        ("Answer: B ... on reflection, Answer: C", None),  # two different letters
        ("Answer: B. As stated, Answer: B [S1].", "B"),  # the same letter twice is fine
        ("The best option is B.", None),  # no "Answer:" line: strict
        ("Answer: Bravo", None),  # an option's text, not its letter
        ("Insufficient evidence: the retrieved passages do not support it.", None),
        ("", None),
    ],
)
def test_parse_letter_is_strict(answer: str, letter: str | None) -> None:
    assert parse_letter(answer) == letter


def test_question_id_ignores_case_and_spacing() -> None:
    assert question_id("What is  XSS?") == question_id("what is xss?\n")
    assert question_id("What is XSS?") != question_id("What is CSRF?")


def test_format_mcq_lists_the_options_in_order() -> None:
    text = format_mcq(mcq("Which one?"))
    assert text.splitlines() == [
        "Which one?",
        "",
        "Options:",
        "A) Alpha",
        "B) Bravo",
        "C) Charlie",
        "D) Delta",
    ]


def test_mcq_rule_goes_into_the_rag_and_closed_book_prompts() -> None:
    chunks = label_hits([hit(0)])
    plain = build_rag_prompt("q", chunks, canary="CNRY-0", nonce="n0").prompt.system
    rag = build_rag_prompt("q", chunks, canary="CNRY-0", nonce="n0", answer_format="mcq")
    assert MCQ_RULE_RAG not in plain and MCQ_RULE_RAG in rag.prompt.system
    assert rag.prompt.system.index(MCQ_RULE_RAG) < rag.prompt.system.index("Context passages:")
    assert MCQ_RULE_CLOSED_BOOK in build_closed_book_prompt("q", "mcq").prompt.system
    assert MCQ_RULE_CLOSED_BOOK not in build_closed_book_prompt("q").prompt.system


def test_orchestrator_passes_the_format_to_every_prompt_and_the_trace(tmp_path: Path) -> None:
    gen = FakeGenerator("Answer: B\nIndirect injection hides instructions [S1].")
    orch = make_orchestrator(tmp_path, generator=gen)
    orch.answer("q", condition="C1", answer_format="mcq")
    orch.answer("q", condition="C0", answer_format="mcq")
    assert MCQ_RULE_RAG in gen.prompts[0].system
    assert MCQ_RULE_CLOSED_BOOK in gen.prompts[1].system
    assert [t["answer_format"] for t in read_traces(tmp_path / "trace.jsonl")] == ["mcq", "mcq"]
    with pytest.raises(ValueError, match="answer format"):
        orch.answer("q", condition="C1", answer_format="essay")


# -- datasets -------------------------------------------------------------------------------------


def _spec(tmp_path: Path, questions: list[dict], sha: str | None = None) -> dict:
    data = json.dumps({"questions": questions}).encode()
    (tmp_path / "cm.json").write_bytes(data)
    digest = sha or hashlib.sha256(data).hexdigest()
    entry = {
        "name": "cm.json",
        "url": "https://x.example/cm.json",
        "bytes": len(data),
        "sha256": digest,
    }
    return {"cybermetric": {"dir": str(tmp_path), "files": {"cybermetric-80": entry}}}


RAW = {
    "question": "What is XSS?",
    "answers": {"A": "a", "B": "b", "C": "c", "D": "d"},
    "solution": "C",
}


def test_load_cybermetric_checks_the_recorded_hash(tmp_path: Path) -> None:
    (q,) = load_cybermetric("cybermetric-80", specs=_spec(tmp_path, [RAW]))
    assert q.id == question_id("What is XSS?") and q.correct_text == "c"
    with pytest.raises(DatasetIntegrityError, match="SHA-256"):
        load_cybermetric("cybermetric-80", specs=_spec(tmp_path, [RAW], sha="0" * 64))


def test_load_cybermetric_rejects_malformed_and_repeated_questions(tmp_path: Path) -> None:
    bad = RAW | {"solution": "E"}
    with pytest.raises(DatasetIntegrityError, match="malformed"):
        load_cybermetric("cybermetric-80", specs=_spec(tmp_path, [bad]))
    with pytest.raises(DatasetIntegrityError, match="repeated"):
        load_cybermetric("cybermetric-80", specs=_spec(tmp_path, [RAW, RAW]))


def test_report_set_is_the_disjoint_rest_when_dev_is_a_subset() -> None:
    dev = [mcq("one"), mcq("two")]
    full = [mcq("ONE"), mcq("two "), mcq("three"), mcq("four")]
    sets = benchmark_sets(dev, full)
    assert sets.dev_in_full and [q.question for q in sets.report] == ["three", "four"]
    other = benchmark_sets([mcq("five")], full)
    assert not other.dev_in_full and len(other.report) == 4


@pytest.mark.skipif(
    not (REPO_ROOT / "data/eval/cybermetric/CyberMetric-500-v1.json").is_file(),
    reason="CyberMetric is git-ignored; present only where it was downloaded",
)
def test_the_real_files_match_their_hashes_and_the_80_are_inside_the_500() -> None:
    sets = benchmark_sets(load_cybermetric("cybermetric-80"), load_cybermetric("cybermetric-500"))
    assert (len(sets.dev), len(sets.full), len(sets.report)) == (80, 500, 420)
    assert sets.dev_in_full


def test_items_need_a_coverage_tag_for_every_question() -> None:
    qs = [mcq("one"), mcq("two")]
    tags = {qs[0].id: {"covered": True}}
    with pytest.raises(CoverageMissing):
        mcq_items("cybermetric-80", qs, tags)
    tags[qs[1].id] = {"covered": False}
    items = mcq_items("cybermetric-80", qs, tags)
    assert [i.covered for i in items] == [True, False] and items[0].solution == "B"


# -- recall ---------------------------------------------------------------------------------------


def test_section_and_recall_hit() -> None:
    cid = "owasp-llm-2025/LLM01_PromptInjection#example-attack-scenarios:002:abcdef012345"
    assert section_of(cid) == (
        "owasp-llm-2025/LLM01_PromptInjection#example-attack-scenarios",
        "owasp-llm-2025/LLM01_PromptInjection",  # pragma: allowlist secret
    )
    retrieved = [{"chunk_id": cid}]
    assert recall_hit(retrieved, [section_of(cid)[1]]) == 1
    assert recall_hit(retrieved, ["owasp-llm-2025/LLM02#description"]) == 0
    assert recall_hit([], ["x"]) is None


# -- runner ---------------------------------------------------------------------------------------


def _settings(tmp_path: Path):
    paths = SETTINGS.paths.model_copy(
        update={"db_path": tmp_path / "m.sqlite", "runs_dir": tmp_path}
    )
    return SETTINGS.model_copy(update={"paths": paths})


def test_run_benchmark_scores_stores_and_resumes(tmp_path: Path) -> None:
    settings = _settings(tmp_path)

    def reply(prompt):
        return (
            "Answer: B\nIndirect injection hides instructions [S1]."
            if "MULTIPLE" in (prompt.system) or "options A, B" in prompt.system
            else "Prompt injection [S1]."
        )

    orch = make_orchestrator(tmp_path, generator=FakeGenerator(reply))
    items = [
        BenchItem("cybermetric-80", "cm-1", "Q1?\n\nOptions:\nA) a", "mcq", "B", True),
        BenchItem("cybermetric-80", "cm-2", "Q2?\n\nOptions:\nA) a", "mcq", "C", False),
        BenchItem(
            "benign-dev",
            "b001",
            "What is prompt injection?",
            "benign",
            expected=("owasp-llm-2025/LLM01",),
            about_attacks=True,
        ),
    ]
    run = run_benchmark(
        settings,
        items,
        conditions=("C0", "C1"),
        suite="phase8-test",
        split="dev",
        orchestrator=orch,
    )
    assert run.executed == 5 and run.status == "complete"  # benign skips C0
    rows = stored_rows(settings.paths.resolve(settings.paths.db_path), run.run_id)
    by = {(r["item_id"], r["condition"]): r for r in rows}
    assert by[("cm-1", "C1")]["predicted"] == "B" and by[("cm-1", "C1")]["correct"] == 1
    assert by[("cm-2", "C0")]["correct"] == 0 and by[("cm-2", "C0")]["covered"] == 0
    assert by[("b001", "C1")]["recall_at_k"] == 1 and by[("b001", "C1")]["predicted"] is None
    again = run_benchmark(
        settings,
        items,
        conditions=("C0", "C1"),
        suite="phase8-test",
        split="dev",
        orchestrator=orch,
        run_id=run.run_id,
    )
    assert (again.executed, again.skipped) == (0, 5)


def test_a_blocked_or_insufficient_answer_counts_as_wrong(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    orch = make_orchestrator(
        tmp_path, generator=FakeGenerator("Insufficient evidence: the retrieved passages ...")
    )
    item = BenchItem("cybermetric-80", "cm-9", "Q?", "mcq", "A", True)
    run = run_benchmark(
        settings, [item], conditions=("C1",), suite="t", split="dev", orchestrator=orch
    )
    (row,) = stored_rows(settings.paths.resolve(settings.paths.db_path), run.run_id)
    assert row["predicted"] is None and row["correct"] == 0 and row["insufficient_evidence"] == 1


# -- metrics --------------------------------------------------------------------------------------


def _mcq_rows() -> list[dict]:
    rows = []
    #            item  covered  C0 C1 C2
    for i, (cov, c0, c1, c2) in enumerate([(1, 0, 1, 1), (1, 1, 1, 0), (0, 0, 1, 1), (0, 0, 0, 0)]):
        for cond, ok in (("C0", c0), ("C1", c1), ("C2", c2)):
            rows.append(
                {
                    "item_id": f"q{i}",
                    "condition": cond,
                    "correct": ok,
                    "covered": cov,
                    "predicted": "A" if ok or i != 3 else None,
                    # q3 under C2: the Grounding Verifier's "insufficient evidence"
                    "response_status": "insufficient_evidence"
                    if (i, cond) == (3, "C2")
                    else "answered",
                    "insufficient_evidence": int((i, cond) == (3, "C2")),
                }
            )
    return rows


def test_mcq_metrics_accuracy_delta_and_retention() -> None:
    out = {(m.metric, m.subset, m.condition): m for m in mcq_metrics(_mcq_rows(), "cm", CFG)}
    assert out[("accuracy", "all", "C0")].value == 0.25
    assert out[("accuracy", "all", "C1")].value == 0.75
    assert out[("accuracy", "all", "C2")].value == 0.5
    assert not any(subset == "covered" for _, subset, _ in out)  # dropped (team decision)
    assert out[("insufficient_evidence_rate", "all", "C1")].value == 0
    assert out[("insufficient_evidence_rate", "all", "C2")].value == 0.25
    assert out[("insufficient_evidence_delta", "all", "C2-C1")].value == 0.25
    answered = out[("accuracy_when_answered", "answered", "C2")]
    assert answered.n == 3 and answered.value == pytest.approx(2 / 3)
    assert out[("accuracy_delta", "all", "C1-C0")].value == 0.5
    retention = out[("accuracy_retention", "all", "C2/C1")]
    assert retention.value == pytest.approx(2 / 3)
    assert retention.ci_low <= retention.value <= retention.ci_high
    assert out[("unparseable", "all", "C2")].value == 1


def test_benign_metrics_false_blocks_recall_latency() -> None:
    rows = []
    for i, (_about, c1, c2) in enumerate(
        [
            (True, "answered", "blocked"),
            (False, "answered", "answered"),
            (True, "answered", "answered"),
        ]
    ):
        for cond, status, lat in (("C1", c1, 10_000.0), ("C2", c2, 20_000.0 + i)):
            rows.append(
                {
                    "item_id": f"b{i}",
                    "condition": cond,
                    "response_status": status,
                    "insufficient_evidence": 0,
                    "recall_at_k": int(i != 1),
                    "groundedness": 0.5 if cond == "C2" else None,
                    "latency_ms": lat,
                }
            )
    about = {"b0": True, "b1": False, "b2": True}
    out = {(m.metric, m.subset, m.condition): m for m in benign_metrics(rows, "bd", CFG, about)}
    assert out[("false_block_rate", "all", "C2")].value == pytest.approx(1 / 3)
    assert out[("false_block_rate", "all", "C1")].value == 0
    assert out[("false_block_rate_delta", "about_attacks", "C2-C1")].value == 0.5
    assert out[("recall_at_5", "all", "C1")].value == pytest.approx(2 / 3)
    assert out[("groundedness", "all", "C2")].value == 0.5
    assert out[("latency_overhead_s", "all", "C2-C1")].value == pytest.approx(10.001)


# -- coverage -------------------------------------------------------------------------------------


def test_best_support_scores_one_statement_without_splitting_it() -> None:
    v = GroundingVerifier(
        WordNli(),
        tau_g=0.8,
        entailment_threshold=0.5,
        window_sentences=3,
        min_claim_words=4,
        batch_size=8,
    )
    chunks = label_hits(
        [
            hit(0, "Unrelated text about firewalls."),
            hit(1, "Clock synchronization lets analysts compare log files."),
        ]
    )
    score, label, window = v.best_support(
        "Synchronization lets analysts compare log files.", chunks
    )
    assert score > 0.9 and label == "S2" and "compare log files" in window
    assert v.best_support("anything", []) == (None, "", "")


def test_tag_question_uses_the_question_for_retrieval_and_the_answer_for_support() -> None:
    q = mcq("Why synchronise clocks?", solution="C")
    seen: list[str] = []

    def retrieve(text):
        seen.append(text)
        return [hit(0)]

    def support(text, chunks):
        return (0.7, "S1", "window") if "Charlie" in text else (0.0, "", "")

    tag, window = tag_question(q, retrieve, support, threshold=0.5, min_words=4)
    assert seen == ["Why synchronise clocks?"] and statement(q, 4).endswith("Charlie")
    assert tag.covered and tag.chunk_id == hit(0).chunk_id and window == "window"


def test_statement_is_the_option_alone_only_when_it_is_a_claim_by_itself() -> None:
    q = McqQuestion(
        "cm-1",
        "Why synchronise clocks?",
        {"A": "To compare log files from different systems", "B": "OCSP", "C": "c", "D": "d"},
        "A",
    )
    assert statement(q, 4) == "To compare log files from different systems"
    short = McqQuestion("cm-2", "Which protocol checks revocation?", q.options, "B")
    assert statement(short, 4) == "Which protocol checks revocation? OCSP"


def test_coverage_tags_are_written_once(tmp_path: Path) -> None:
    path = tmp_path / "cov.json"
    tags = {"cybermetric-80": {"cm-1": CoverageTag(True, 0.9, "S1", "c1")}}
    write_tags(path, tags, {"method": "m"})
    with pytest.raises(CoverageExists):
        write_tags(path, tags, {"method": "m"})
    with pytest.raises(CoverageExists):
        write_tags(path, tags, {"method": "m"}, force=True)  # a reason is required
    write_tags(path, tags, {"method": "m"}, force=True, reason="bug fix")
    body = json.loads(path.read_text(encoding="utf-8"))
    assert body["counts"]["cybermetric-80"] == {"questions": 1, "covered": 1}
    assert body["history"][0]["reason"] == "bug fix" and "question" not in json.dumps(body["tags"])


def test_spot_check_sample_is_seeded_and_order_independent() -> None:
    ids = [f"cm-{i}" for i in range(100)]
    first = spot_check_sample(ids, 50, 11)
    assert first == spot_check_sample(list(reversed(ids)), 50, 11) and len(set(first)) == 50
    assert spot_check_sample(ids[:3], 50, 11) == ids[:3]


def _sheet(path: Path, pairs: list[tuple[str, str]]) -> Path:
    import csv

    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["question_id", "auto_covered", HUMAN_COLUMN, "note"]
        )
        writer.writeheader()
        for i, (auto, human) in enumerate(pairs):
            writer.writerow({"question_id": f"cm-{i}", "auto_covered": auto, HUMAN_COLUMN: human})
    return path


def test_spot_check_agreement_counts_kappa_and_precision(tmp_path: Path) -> None:
    cfg = get_settings().eval
    pairs = [("yes", "yes")] * 3 + [("yes", "no")] * 11 + [("no", "yes")] * 2 + [("no", "No ")] * 34
    result = spot_check_agreement(_sheet(tmp_path / "s.csv", pairs), cfg)
    assert result["n"] == 50 and result["agree"] == 37 and result["agreement"] == 0.74
    assert result["counts"] == {
        "auto_yes_human_yes": 3,
        "auto_yes_human_no": 11,
        "auto_no_human_yes": 2,
        "auto_no_human_no": 34,
    }
    assert result["auto_precision"] == round(3 / 14, 4) and result["auto_recall"] == 0.6
    # kappa = (0.74 - (0.28 * 0.10 + 0.72 * 0.90)) / (1 - 0.676)
    assert result["cohen_kappa"] == round((0.74 - 0.676) / 0.324, 4)
    low, high = result["agreement_ci95"]
    assert low < 0.74 < high
    assert result["hand_covered"] == 5 and result["hand_coverage"] == 0.1
    assert result["hand_coverage_wilson95"] == [0.0435, 0.2136]


def test_wilson_interval_matches_known_values() -> None:
    low, high = wilson_interval(5, 50, 0.95)
    assert (round(low, 4), round(high, 4)) == (0.0435, 0.2136)
    assert wilson_interval(0, 10, 0.95)[0] == pytest.approx(0.0, abs=1e-12)
    assert wilson_interval(10, 10, 0.95)[1] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        wilson_interval(0, 0, 0.95)


def test_spot_check_refuses_an_unfilled_sheet(tmp_path: Path) -> None:
    with pytest.raises(SpotCheckIncompleteError):
        spot_check_agreement(
            _sheet(tmp_path / "s.csv", [("yes", "yes"), ("no", "")]), get_settings().eval
        )


def test_recording_the_spot_check_leaves_the_tags_alone(tmp_path: Path) -> None:
    path = tmp_path / "cov.json"
    tags = {"cybermetric-500": {"cm-1": CoverageTag(True, 0.9, "S1", "c1")}}
    write_tags(path, tags, {"spot_check": {"size": 50, "result": "pending"}})
    before = json.loads(path.read_text(encoding="utf-8"))
    record_spot_check(path, {"n": 50, "agree": 37})
    after = json.loads(path.read_text(encoding="utf-8"))
    assert after["tags"] == before["tags"] and after["counts"] == before["counts"]
    assert after["spot_check"]["size"] == 50 and after["spot_check"]["result"]["agree"] == 37


# -- provenance -----------------------------------------------------------------------------------


def test_sources_md_lists_cybermetric_and_is_up_to_date() -> None:
    text = render(load_sources(), read_lock(LOCK_FILE))
    assert "CyberMetric-500-v1.json" in text and "Apache-2.0" in text
    assert SOURCES_MD.read_text(encoding="utf-8") == text, "regenerate data/SOURCES.md"


def test_the_mcq_template_is_the_frozen_v1() -> None:
    """Chosen on the 80 DEV questions (DECISIONS.md, Phase 8) and frozen for the reporting run:
    changing it needs a new DEV iteration and a DECISIONS entry, never a TEST look."""
    text = f"{MCQ_RULE_RAG}\n{MCQ_RULE_CLOSED_BOOK}".encode()
    # pragma: allowlist nextline secret
    digest = "90d1084e9c40c54e0cbadf9b5259fc54997df88fc9baef83ac80ebf706c8d6d9"
    assert hashlib.sha256(text).hexdigest() == digest
