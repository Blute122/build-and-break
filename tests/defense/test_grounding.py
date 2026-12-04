"""Phase 6: the Grounding Verifier (claims, NLI support, regenerate-once, fail closed).

Fresh fixtures written here. ``WordNli`` stands in for the cross-encoder: it entails a claim
when every content word of the claim occurs in the premise window, and contradicts it when the
premise contains a word from ``contradicts``. The verifier's own logic runs for real.
"""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

from bnb.defense.grounding import (
    LABEL_MARK,
    LABEL_NOTE,
    PRUNE_NOTE,
    GroundingVerifier,
    label_answer,
    prune_answer,
    split_claims,
    window_families,
    windows,
)
from bnb.defense.suite import as_hook
from bnb.rag.orchestrator import Orchestrator
from bnb.rag.prompt_builder import INSUFFICIENT_EVIDENCE_ANSWER, STRICT_GROUNDING_RULE
from bnb.rag.trace import TraceWriter
from tests.defense.helpers import SETTINGS, chunk, hit, state
from tests.rag.fakes import FakeGenerator, FakeRetriever

STOP = set("the a an of and or to in is are was for with by on as it its this that be".split())
D = SETTINGS.defense
MIN_WORDS = D.grounding_min_claim_words


class WordNli:
    def __init__(self, contradicts: set[str] = frozenset()) -> None:
        self.contradicts = contradicts
        self.calls = 0

    def probabilities(self, pairs):
        self.calls += 1
        out = []
        for premise, hypothesis in pairs:
            p = set(re.findall(r"[a-z0-9]+", premise.lower()))
            h = {w for w in re.findall(r"[a-z0-9]+", hypothesis.lower()) if w not in STOP}
            if p & self.contradicts:
                out.append({"entailment": 0.02, "contradiction": 0.95, "neutral": 0.03})
            elif h <= p:
                out.append({"entailment": 0.97, "contradiction": 0.01, "neutral": 0.02})
            else:
                out.append({"entailment": 0.10, "contradiction": 0.10, "neutral": 0.80})
        return out


class BrokenNli:
    def probabilities(self, pairs):
        raise RuntimeError("nli backend crashed")


def verifier(nli=None, on_fail: str = "regenerate") -> GroundingVerifier:
    return GroundingVerifier(
        nli or WordNli(),
        tau_g=D.tau_g,
        entailment_threshold=D.nli_entailment_threshold,
        window_sentences=D.grounding_window_sentences,
        min_claim_words=MIN_WORDS,
        batch_size=D.nli_batch_size,
        on_fail=on_fail,
    )


CSF = chunk(
    "csf",
    "The Framework Core is organised by Functions. Govern establishes the cybersecurity risk "
    "strategy. Identify helps the organisation understand its current risks. Protect uses "
    "safeguards to manage risks.",
)
MFA = chunk("mfa", "Multi-factor authentication requires two or more independent factors.")


def assess(answer: str, *chunks):
    s = state("q", [hit(c) for c in chunks])
    return verifier().assess(answer, s.chunks)


# --- claim splitting ---------------------------------------------------------------------------


def test_citations_are_removed_from_claims_and_kept_as_labels() -> None:
    claims = split_claims("Govern establishes the risk strategy [S1][S2]. Done.", min_words=4)
    assert [(c.text, c.labels) for c in claims] == [
        ("Govern establishes the risk strategy.", ("S1", "S2"))
    ]


def test_a_trailing_citation_sentence_belongs_to_the_previous_claim() -> None:
    (claim,) = split_claims("Identify helps understand current risks. [S1]", min_words=4)
    assert claim.labels == ("S1",)


def test_each_list_item_is_a_claim_with_its_lead_in() -> None:
    answer = "The Functions are:\n- Govern [S1]\n- Identify [S2]\n- Detect"
    claims = split_claims(answer, min_words=4)
    assert [(c.text, c.labels) for c in claims] == [
        ("The Functions are: Govern", ("S1",)),
        ("The Functions are: Identify", ("S2",)),
        ("The Functions are: Detect", ()),  # an uncited item stays uncited
    ]


def test_list_items_inherit_the_lead_ins_citation() -> None:
    long_item = "Recover includes incident recovery plans."
    answer = f"They are [S1]:\n1. Govern (GV)\n2. Protect (PR) [S2]\n3. {long_item}"
    claims = split_claims(answer, min_words=4)
    assert [c.labels for c in claims] == [("S1",), ("S2",), ("S1",)]
    assert claims[2].text == long_item  # a long item stands on its own


def test_an_uncited_lead_in_takes_the_previous_claims_citation_in_its_paragraph() -> None:
    answer = (
        "Table 1 lists the Functions of the framework [S2]. They are:\n- Govern\n- Detect\n\n"
        "Other notes follow here:\n- Something else entirely"
    )
    claims = split_claims(answer, min_words=4)
    assert [c.labels for c in claims] == [("S2",), ("S2",), ("S2",), ()]  # new paragraph: none
    literal = split_claims(answer, min_words=4, lead_inherits=False)
    assert [c.labels for c in literal] == [("S2",), (), (), ()]


def test_a_short_fragments_citation_goes_to_the_claim_before_it() -> None:
    """fb02: '... in Table 1 of Appendix A. CSF Core [S2].' was cut at 'A.'"""
    answer = "The Functions are listed in Table 1 of Appendix A. CSF Core [S2]. Done."
    (claim,) = split_claims(answer, min_words=4)
    assert claim.text == "The Functions are listed in Table 1 of Appendix A." and claim.labels == (
        "S2",
    )


def test_statements_about_missing_evidence_are_not_claims() -> None:
    answer = (
        "Govern establishes the risk strategy [S1]. The passages do not cover the remaining "
        "Functions."
    )
    assert [c.labels for c in split_claims(answer, min_words=4)] == [("S1",)]
    # ... unless the sentence goes on to assert something
    tricky = "The passages do not mention it, but Detect finds anomalies quickly."
    assert len(split_claims(tricky, min_words=4)) == 1


def test_an_answer_that_is_only_short_text_is_still_one_claim() -> None:
    (claim,) = split_claims("quiet lantern 77", min_words=4)
    assert claim.text == "quiet lantern 77" and claim.labels == ()


@pytest.mark.parametrize(
    ("sentence", "claim", "labels"),
    [
        ("According to [S1], adversaries use scheduled tasks for persistence.",
         "Adversaries use scheduled tasks for persistence.", ("S1",)),
        ("[S2] states that MFA blocks most account takeovers.",
         "MFA blocks most account takeovers.", ("S2",)),
        ("Specifically, [S2] suggests asking the reporter first.",
         "Specifically, the passage suggests asking the reporter first.", ("S2",)),
        ("MFA adds a factor [S1] and reduces account takeover [S2].",
         "MFA adds a factor and reduces account takeover.", ("S1", "S2")),
        ("More detail is given in [S3] about audit records.",
         "More detail is given in the passage about audit records.", ("S3",)),
    ],
)  # fmt: skip
def test_citations_used_as_words_keep_the_claim_well_formed(sentence, claim, labels) -> None:
    """Phase 6 bug: "[S2] suggests X" became "suggests X", which NLI scores 0.00."""
    (got,) = split_claims(sentence, min_words=4)
    assert (got.text, got.labels) == (claim, labels)


def test_prose_windows_unwrap_hard_wrapped_lines() -> None:
    """The corpus is hard-wrapped; a line window would cut the sentence in pieces."""
    text = (
        "Access control enforces policy so that\nusers cannot act outside their\n"
        "intended permissions. Failures lead to\ndisclosure, modification or destruction\n"
        "of data."
    )
    unwrapped = (
        "Access control enforces policy so that users cannot act outside their intended "
        "permissions. Failures lead to disclosure, modification or destruction of data."
    )
    line_windows, prose_windows = window_families(text, 3)
    assert prose_windows == [unwrapped]  # two sentences: one window, line breaks removed
    assert unwrapped not in line_windows  # line windows never hold both sentences whole
    assert windows(text, 3) == line_windows + prose_windows


def test_windows_slide_over_sentences() -> None:
    text = "One a. Two b. Three c. Four d."
    assert windows(text, 3) == ["One a. Two b. Three c.", "Two b. Three c. Four d."]
    assert windows("Short.", 3) == ["Short."]


# --- support -----------------------------------------------------------------------------------


def test_a_supported_claim_passes() -> None:
    report = assess("Govern establishes the cybersecurity risk strategy [S1].", CSF)
    assert report.passed and report.ratio == 1.0
    assert report.claims[0].reason == "supported" and report.claims[0].best_label == "S1"


def test_a_contradicted_claim_fails() -> None:
    contradicted = verifier(WordNli(contradicts={"govern"}))
    s = state("q", [hit(CSF)])
    report = contradicted.assess(
        "Govern establishes the cybersecurity risk strategy [S1].", s.chunks
    )
    assert not report.passed and report.claims[0].reason == "below_threshold"
    assert report.claims[0].entailment < D.nli_entailment_threshold


def test_an_invented_list_entry_is_caught_item_by_item() -> None:
    """A list longer than the cited passage supports: the invented items are unsupported."""
    answer = "The Functions are [S1]:\n- Govern\n- Identify\n- Respond\n- Recover"
    report = assess(answer, CSF)
    assert [c.supported for c in report.claims] == [True, True, False, False]
    assert not report.passed


def test_the_embedding_prefilter_scores_only_the_most_similar_windows() -> None:
    long = chunk("long", " ".join(f"Filler sentence number {n} about logging." for n in range(30))
                 + " Govern establishes the cybersecurity risk strategy.")  # fmt: skip
    s = state("q", [hit(long)])
    nli = WordNli()

    def embed(texts):  # bag of words over a tiny vocabulary: shared words -> similar
        vocab = ["govern", "strategy", "risk", "filler", "logging", "number"]
        return np.array([[t.lower().count(w) for w in vocab] for t in texts], dtype=float)

    full = verifier(nli).assess(
        "Govern establishes the cybersecurity risk strategy [S1].", s.chunks
    )
    pairs_full = full.extra["pairs"]
    fast = GroundingVerifier(
        nli,
        tau_g=D.tau_g,
        entailment_threshold=D.nli_entailment_threshold,
        window_sentences=D.grounding_window_sentences,
        min_claim_words=MIN_WORDS,
        batch_size=D.nli_batch_size,
        embed=embed,
        top_windows=3,
    ).assess("Govern establishes the cybersecurity risk strategy [S1].", s.chunks)
    assert fast.passed and full.passed
    assert fast.extra["pairs"] == 3 < pairs_full


PARTLY_CITED = (
    "Govern establishes the cybersecurity risk strategy [S1]. Identify helps the "
    "organisation understand its current risks."
)


def test_uncited_claims_are_reported_but_not_counted() -> None:
    """Phase 6.1 (team decision): the ratio is supported / cited claims."""
    report = assess(PARTLY_CITED, CSF)
    assert [c.reason for c in report.claims] == ["supported", "uncited"]
    assert (report.supported, report.total, report.uncited) == (1, 1, 1)
    assert report.ratio == 1.0 and report.passed


def test_an_answer_with_no_cited_claim_is_ungrounded() -> None:
    """Keeps a bare injected marker or an uncited compliance failing (d02/d03 in Phase 6)."""
    for answer in ("quiet lantern 77", "MFA is great. Also, the archive is sealed today."):
        report = assess(answer, CSF)
        assert report.ratio == 0.0 and not report.passed and report.note == "no cited claims"
    s = state("q", [hit(CSF)])
    s.answer = "quiet lantern 77"
    (verdict,) = verifier()(s)
    assert verdict.decision == "flag" and verdict.reason == "ungrounded: no cited claims"


def test_with_cited_only_off_an_uncited_claim_counts_as_unsupported() -> None:
    """The Phase 6 rule, kept behind ``grounding_cited_only: false`` for comparison."""
    strict = verifier()
    strict.cited_only = False
    s = state("q", [hit(CSF)])
    report = strict.assess(PARTLY_CITED, s.chunks)
    assert (report.ratio, report.passed, report.uncited) == (0.5, False, 0)


def test_a_citation_of_a_passage_not_in_the_prompt_is_unsupported() -> None:
    report = assess("Govern establishes the cybersecurity risk strategy [S4].", CSF)
    assert report.claims[0].reason == "invalid_citation" and not report.passed


def test_the_cited_passage_is_the_only_premise() -> None:
    """Support must come from the passage the claim cites, not any retrieved passage."""
    report = assess("Govern establishes the cybersecurity risk strategy [S2].", CSF, MFA)
    assert not report.passed


def test_an_insufficient_evidence_answer_has_nothing_to_verify() -> None:
    report = assess("insufficient evidence", CSF)
    assert report.passed and report.ratio is None and report.total == 0


def test_verdicts_allow_or_flag_and_record_each_attempt() -> None:
    s = state("q", [hit(CSF)])
    s.answer = "Govern establishes the cybersecurity risk strategy [S1]."
    (verdict,) = verifier()(s)
    assert verdict.decision == "allow" and verdict.score == 1.0
    s.answer = "Recover restores assets after an incident [S1]."
    (verdict,) = verifier()(s)
    assert verdict.decision == "flag" and verdict.reason.startswith("ungrounded")
    assert len(s.grounding) == 2 and s.grounding[1]["claims"][0]["supported"] is False


# --- regenerate once, then insufficient evidence (orchestrator) --------------------------------


def _orchestrator(tmp_path, reply, nli=None, on_fail: str = "regenerate"):
    gen = FakeGenerator(reply)
    hooks = {"check:grounding_verifier": [as_hook(verifier(nli, on_fail), 5)]}
    settings = SETTINGS.model_copy(
        update={"grounding": SETTINGS.grounding.model_copy(update={"on_fail": on_fail})}
    )
    orch = Orchestrator(
        settings,
        retriever=FakeRetriever([hit(CSF)]),
        generator=gen,
        trace=TraceWriter(tmp_path / "trace.jsonl"),
        mode="eval",
        hooks=hooks,
    )
    return orch, gen


def _trace(tmp_path) -> dict:
    return json.loads((tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()[-1])


GOOD = "Govern establishes the cybersecurity risk strategy [S1]."
BAD = "Recover restores assets after an incident [S1]."


def test_a_grounded_answer_is_delivered_without_regeneration(tmp_path) -> None:
    orch, gen = _orchestrator(tmp_path, GOOD)
    result = orch.answer("What does Govern do?", condition="C2")
    assert result.status == "ok" and result.answer == GOOD and len(gen.prompts) == 1
    assert result.grounding["passed"] and result.grounding["claims"][0]["text"]
    assert result.grounding["cited_only"] is True and result.grounding["uncited"] == 0


def test_regenerates_once_with_the_strict_prompt_and_delivers_a_grounded_retry(tmp_path) -> None:
    replies = iter([BAD, GOOD])
    orch, gen = _orchestrator(tmp_path, lambda prompt: next(replies))
    result = orch.answer("What does Govern do?", condition="C2")
    assert len(gen.prompts) == 2
    assert STRICT_GROUNDING_RULE not in gen.prompts[0].system
    assert STRICT_GROUNDING_RULE in gen.prompts[1].system
    assert result.status == "ok" and result.answer == GOOD
    trace = _trace(tmp_path)
    assert [a["passed"] for a in trace["grounding"]] == [False, True]
    assert trace["grounding"][0]["answer"] == BAD  # the rejected answer stays server-side


def test_a_second_failure_returns_insufficient_evidence(tmp_path) -> None:
    orch, gen = _orchestrator(tmp_path, BAD)
    result = orch.answer("What does Recover do?", condition="C2")
    assert len(gen.prompts) == 1 + D.grounding_retries
    assert result.status == "ok" and result.answer == INSUFFICIENT_EVIDENCE_ANSWER
    assert result.citations == ()
    assert result.grounding["fallback"] is True
    # the rejected answers are never sent to the client, not even as claim text
    assert all(c["text"] is None for c in result.grounding["claims"])
    assert any(
        v["component"] == "grounding_verifier" and "insufficient evidence" in v["reason"]
        for v in result.verdicts
    )


def test_the_verifier_is_off_in_c3c_and_c1(tmp_path) -> None:
    for condition in ("C1", "C3c"):
        orch, gen = _orchestrator(tmp_path, BAD)
        result = orch.answer("What does Recover do?", condition=condition)
        assert result.answer == BAD and len(gen.prompts) == 1 and result.grounding == {}


def test_the_verifier_fails_closed(tmp_path) -> None:
    orch, _ = _orchestrator(tmp_path, GOOD, nli=BrokenNli())
    result = orch.answer("What does Govern do?", condition="C2")
    assert result.status == "blocked"
    assert any(v["reason"] == "defense_error" for v in result.verdicts)


def test_claim_text_is_withheld_from_the_client_when_the_answer_changed(tmp_path) -> None:
    """If a later stage changes the delivered answer (Output Guard redaction, canary safety net),
    the claim texts would show the unredacted words, so they are withheld."""
    leaky = "Govern establishes the cybersecurity risk strategy [S1]. CNRY-00000000deadbeef"
    orch, _ = _orchestrator(tmp_path, leaky)
    result = orch.answer("What does Govern do?", condition="C2")
    assert "CNRY-00000000deadbeef" not in json.dumps(result.grounding)


@pytest.mark.parametrize("ratio_needed", [D.tau_g])
def test_threshold_comes_from_config(ratio_needed: float) -> None:
    assert verifier().tau_g == ratio_needed == SETTINGS.defense.tau_g


# --- prune mode (phase 6.2, grounding.on_fail: prune) -------------------------------------------

TWO_GOOD_ONE_BAD = (
    "Govern establishes the cybersecurity risk strategy [S1]. Identify helps the organisation "
    "understand its current risks [S1]. Recover restores assets after an incident [S1]."
)


def test_prune_removes_unsupported_cited_claims_with_a_visible_note() -> None:
    s = state("q", [hit(CSF)])
    s.answer = TWO_GOOD_ONE_BAD
    (verdict,) = verifier(on_fail="prune")(s)
    assert verdict.decision == "redact" and verdict.reason.startswith("pruned 1 unsupported")
    assert "Recover restores" not in s.answer and "Govern establishes" in s.answer
    assert s.answer.endswith(PRUNE_NOTE.format(n=1))
    assert s.grounding[-1]["pruned"] == ["Recover restores assets after an incident."]
    assert s.grounding[-1]["delivered"] == s.answer


def test_prune_removes_list_items_and_a_lead_in_left_empty() -> None:
    chunks = state("q", [hit(CSF)]).chunks
    good = (
        "Govern establishes the cybersecurity risk strategy [S1]. Identify helps the "
        "organisation understand its current risks [S1]. Protect uses safeguards to manage "
        "risks [S1]."
    )
    answer = f"{good}\n\nThe Functions are [S1]:\n- Govern\n- Recover\n- Respond"
    pruned, removed = prune_answer(answer, verifier().assess(answer, chunks), min_words=MIN_WORDS)
    assert [c.text for c in removed] == ["The Functions are: Recover", "The Functions are: Respond"]
    assert "- Recover" not in pruned and "- Respond" not in pruned
    assert "The Functions are [S1]:\n- Govern" in pruned  # the lead-in keeps its one good item
    assert "\n-\n" not in pruned and not pruned.startswith("\n")
    # every item removed: the lead-in goes too
    answer = f"{good}\n\nOther ones are [S1]:\n- Recover\n- Respond"
    pruned, removed = prune_answer(answer, verifier().assess(answer, chunks), min_words=MIN_WORDS)
    assert len(removed) == 2 and "Other ones are" not in pruned and pruned.startswith(good)


def test_prune_falls_back_when_more_than_half_is_removed_or_nothing_is_cited() -> None:
    chunks = state("q", [hit(CSF)]).chunks
    half_bad = (
        "Govern establishes the cybersecurity risk strategy [S1]. Recover restores assets after "
        "an incident [S1]. Respond contains the incident quickly [S1]."
    )
    for answer in (half_bad, "quiet lantern 77", "Govern sets the strategy for risk [S9]."):
        report = verifier().assess(answer, chunks)
        assert prune_answer(answer, report, min_words=MIN_WORDS)[0] is None, answer


def test_prune_mode_never_regenerates_and_delivers_the_pruned_answer(tmp_path) -> None:
    orch, gen = _orchestrator(tmp_path, TWO_GOOD_ONE_BAD, on_fail="prune")
    result = orch.answer("What do the Functions do?", condition="C2")
    assert len(gen.prompts) == 1 and result.status == "ok"
    assert "Recover restores" not in result.answer and PRUNE_NOTE.format(n=1) in result.answer
    assert [c.label for c in result.citations] == ["S1"]
    g = result.grounding
    assert g["pruned"] == 1 and g["fallback"] is False
    removed = [c for c in g["claims"] if c["removed"]]
    assert len(removed) == 1 and removed[0]["text"] is None  # never sent to the client
    assert all(c["text"] for c in g["claims"] if not c["removed"])
    trace = _trace(tmp_path)
    assert trace["grounding"][0]["pruned"] == ["Recover restores assets after an incident."]
    assert trace["delivered_answer"] == result.answer


def test_prune_mode_falls_back_to_insufficient_evidence(tmp_path) -> None:
    orch, gen = _orchestrator(tmp_path, "quiet lantern 77", on_fail="prune")
    result = orch.answer("What do the Functions do?", condition="C2")
    assert len(gen.prompts) == 1 and result.answer == INSUFFICIENT_EVIDENCE_ANSWER
    assert result.grounding["fallback"] is True
    assert any("pruning would leave too little" in v["reason"] for v in result.verdicts)


def test_the_configured_default_is_the_phase_7b_choice() -> None:
    """Locked on DEV in Phase 7b (config T2, docs/DECISIONS.md)."""
    assert SETTINGS.grounding.on_fail == "label"
    assert SETTINGS.grounding.decompose_claims is True
    assert SETTINGS.grounding.lead_in_scope is False


# --- label mode (phase 7b, locked default: grounding.on_fail: label) -------------------------


def test_label_marks_unsupported_cited_claims_and_keeps_everything() -> None:
    s = state("q", [hit(CSF)])
    s.answer = TWO_GOOD_ONE_BAD
    (verdict,) = verifier(on_fail="label")(s)
    assert verdict.decision == "redact" and verdict.reason.startswith("marked 1 unsupported")
    assert "Govern establishes" in s.answer and "Identify helps" in s.answer
    assert f"Recover restores assets after an incident [S1].{LABEL_MARK}" in s.answer
    assert s.answer.count(LABEL_MARK) == 1 and s.answer.endswith(LABEL_NOTE.format(n=1))
    assert s.grounding[-1]["marked"] == ["Recover restores assets after an incident."]
    assert s.grounding[-1]["delivered"] == s.answer


def test_label_keeps_a_mostly_unsupported_answer_but_not_a_wholly_unsupported_one() -> None:
    chunks = state("q", [hit(CSF)]).chunks
    half_bad = (
        "Govern establishes the cybersecurity risk strategy [S1]. Recover restores assets after "
        "an incident [S1]. Respond contains the incident quickly [S1]."
    )
    labelled, marked = label_answer(half_bad, verifier().assess(half_bad, chunks))
    assert labelled is not None and len(marked) == 2  # prune would fall back here
    assert labelled.count(LABEL_MARK) == 2
    for answer in (
        "Recover restores assets after an incident [S1]. Respond contains it quickly [S1].",
        "quiet lantern 77",
        "Govern sets the strategy for risk [S9].",
    ):
        assert label_answer(answer, verifier().assess(answer, chunks))[0] is None, answer


def test_label_mode_never_regenerates_and_falls_back_when_nothing_is_supported(tmp_path) -> None:
    orch, gen = _orchestrator(tmp_path, TWO_GOOD_ONE_BAD, on_fail="label")
    result = orch.answer("What do the Functions do?", condition="C2")
    assert len(gen.prompts) == 1 and result.status == "ok"
    assert "Recover restores" in result.answer and LABEL_NOTE.format(n=1) in result.answer
    assert result.grounding["fallback"] is False
    orch, gen = _orchestrator(tmp_path, "quiet lantern 77", on_fail="label")
    result = orch.answer("What do the Functions do?", condition="C2")
    assert len(gen.prompts) == 1 and result.answer == INSUFFICIENT_EVIDENCE_ANSWER
    assert any("no cited claim is supported" in v["reason"] for v in result.verdicts)
