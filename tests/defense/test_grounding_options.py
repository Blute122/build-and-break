"""Phase 7a: the two Grounding Verifier options, both OFF by default until Phase 7b decides.

- ``grounding.lead_in_scope``: a lead-in with its own citation covers the plain paragraphs it
  introduces, up to the next unit with its own citation or the next heading.
- ``grounding.decompose_claims``: rule-based splitting of compound claims before NLI.

Every example here is written fresh for these tests. None comes from the 20 Phase 4 questions
or their answers (fb07 and fb13 motivated the options; they are never test or tuning data).
"""

from __future__ import annotations

import pytest

from bnb.defense.grounding import (
    PRUNE_NOTE,
    GroundingVerifier,
    decompose,
    prune_answer,
    split_claims,
)
from tests.defense.helpers import SETTINGS, chunk, hit, state
from tests.defense.test_grounding import MIN_WORDS, WordNli

D = SETTINGS.defense


def options_verifier(*, scope: bool = False, parts: bool = False) -> GroundingVerifier:
    return GroundingVerifier(
        WordNli(),
        tau_g=D.tau_g,
        entailment_threshold=D.nli_entailment_threshold,
        window_sentences=D.grounding_window_sentences,
        min_claim_words=MIN_WORDS,
        batch_size=D.nli_batch_size,
        on_fail="prune",
        lead_in_scope=scope,
        decompose_claims=parts,
    )


def test_phase_7b_locked_decompose_on_and_lead_in_scope_off() -> None:
    assert SETTINGS.grounding.lead_in_scope is False
    assert SETTINGS.grounding.decompose_claims is True


# --- decompose ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (  # a verb list sharing a subject
            "An analyst should isolate the host, collect volatile memory and preserve the disk "
            "image.",
            [
                "An analyst should isolate the host.",
                "An analyst should collect volatile memory.",
                "An analyst should preserve the disk image.",
            ],
        ),
        (  # an -ing list: the first item starts at the last -ing word
            "Responders begin by isolating the host, capturing memory and preserving the logs.",
            [
                "Responders begin by isolating the host.",
                "Responders begin by capturing memory.",
                "Responders begin by preserving the logs.",
            ],
        ),
        (  # a list opener, with an Oxford comma
            "Common phishing indicators include urgent language, mismatched sender domains, and "
            "unexpected attachments.",
            [
                "Common phishing indicators include urgent language.",
                "Common phishing indicators include mismatched sender domains.",
                "Common phishing indicators include unexpected attachments.",
            ],
        ),
        (  # a list of clauses with their own subjects
            "The scanner reads the manifest, the agent uploads the report and the server stores "
            "it.",
            [
                "The scanner reads the manifest.",
                "The agent uploads the report.",
                "The server stores it.",
            ],
        ),
        (  # semicolon-joined statements
            "TLS certificates expire after a fixed period; expired certificates trigger browser "
            "warnings.",
            [
                "TLS certificates expire after a fixed period.",
                "Expired certificates trigger browser warnings.",
            ],
        ),
        (  # two "and"-joined statements
            "The scanner flags outdated packages and the team patches them within a week.",
            ["The scanner flags outdated packages.", "The team patches them within a week."],
        ),
        (  # "requires that X and that Y": the second part takes the shared head
            "The policy requires that keys are rotated yearly and that retired keys are destroyed.",
            [
                "The policy requires that keys are rotated yearly.",
                "The policy requires that retired keys are destroyed.",
            ],
        ),
    ],
)
def test_decompose_splits_compound_claims(text: str, expected: list[str]) -> None:
    assert decompose(text, min_words=MIN_WORDS) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Detection and response are separate activities.",  # a short "X and Y" subject
        "In 2023, the vendor released a patch and published an advisory.",  # intro + short part
        'The note told staff to "rotate keys, revoke tokens and log out" before leaving.',
        "Controls (AC-2, AC-3 and AC-6) limit who can use an account.",  # list inside brackets
        "Email, SMS and voice calls are common phishing channels.",  # the list is the subject
        "Attackers may target the help desk or the identity provider.",  # "or": no pair split
        "Multi-factor authentication requires two independent factors.",  # nothing compound
    ],
)
def test_decompose_leaves_other_sentences_alone(text: str) -> None:
    assert decompose(text, min_words=MIN_WORDS) == [text]


def test_decompose_keeps_a_short_semicolon_part_with_its_neighbour() -> None:
    text = "Rotate the signing key every year; always."
    assert decompose(text, min_words=MIN_WORDS) == [text]


COMPOUND = (
    "An analyst should isolate the host, collect volatile memory and preserve the disk image "
    "[S1]. Analysts record every action in the case log [S1]."
)


def test_decomposed_parts_share_the_citation_and_the_span() -> None:
    off = split_claims(COMPOUND, min_words=MIN_WORDS)
    on = split_claims(COMPOUND, min_words=MIN_WORDS, decompose_claims=True)
    assert len(off) == 2 and len(on) == 4
    assert {c.labels for c in on} == {("S1",)}
    assert on[0].spans == on[1].spans == on[2].spans == off[0].spans
    assert on[3].spans == off[1].spans


def test_a_cut_off_fragment_citation_reaches_every_part() -> None:
    answer = (
        "An analyst should isolate the host, collect volatile memory and preserve the disk "
        "image. Per IR [S2]."
    )
    claims = split_claims(answer, min_words=MIN_WORDS, decompose_claims=True)
    assert len(claims) == 3 and all(c.labels == ("S2",) for c in claims)
    assert len({c.spans for c in claims}) == 1 and len(claims[0].spans) == 2


IR = chunk(
    "ir",
    "An analyst should isolate the host and collect volatile memory. Analysts record every "
    "action in the case log. The team notifies the incident manager within an hour. Evidence "
    "is stored in a locked evidence room.",
)
IR_ANSWER = (
    "An analyst should isolate the host, collect volatile memory and preserve the disk image "
    "[S1]. Analysts record every action in the case log [S1]. The team notifies the incident "
    "manager within an hour [S1]. Evidence is stored in a locked evidence room [S1]."
)


def test_decomposition_scores_each_part_separately() -> None:
    chunks = state("q", [hit(IR)]).chunks
    report = options_verifier(parts=True).assess(IR_ANSWER, chunks)
    assert [c.supported for c in report.claims] == [True, True, False, True, True, True]
    assert (report.supported, report.total) == (5, 6)
    off = options_verifier().assess(IR_ANSWER, chunks)
    assert [c.supported for c in off.claims] == [False, True, True, True]


def test_pruning_one_part_removes_the_whole_sentence_and_counts_every_part() -> None:
    s = state("q", [hit(IR)])
    s.answer = IR_ANSWER
    report = options_verifier(parts=True).assess(IR_ANSWER, s.chunks)
    pruned, removed = prune_answer(IR_ANSWER, report, min_words=MIN_WORDS)
    assert len(removed) == 3  # all three parts left with the sentence, one was unsupported
    assert "isolate the host" not in pruned and pruned.startswith("Analysts record")
    assert pruned.endswith(PRUNE_NOTE.format(n=3))
    (verdict,) = options_verifier(parts=True)(s)  # 5/6 = 0.83 >= tau_g 0.8: passes as is
    assert verdict.decision == "allow"


def test_prune_reason_names_the_unsupported_share_when_parts_go_together() -> None:
    s = state("q", [hit(IR)])
    s.answer = (
        "An analyst should isolate the host and collect the badge logs [S1]. Analysts record "
        "every action in the case log [S1]. The team notifies the incident manager within an "
        "hour [S1]. Evidence is stored in a locked evidence room [S1]. Evidence is shipped to a "
        "cloud bucket [S1]."
    )
    (verdict,) = options_verifier(parts=True)(s)  # 4/6 < tau_g; 3 of 6 removed, not over half
    assert verdict.decision == "redact"
    assert verdict.reason.startswith("pruned 3 claim(s), 2 unsupported")
    assert len(s.grounding[-1]["pruned"]) == 3
    assert "isolate the host" not in s.answer and "cloud bucket" not in s.answer


# --- lead_in_scope -----------------------------------------------------------------------------

EXAMPLE = (
    "An example from the guidance [S1]:\n\nThe attacker sends a crafted email to the help "
    "desk.\n\nThe help desk then resets the password for the attacker."
)


def test_lead_in_scope_off_leaves_paragraphs_uncited() -> None:
    claims = split_claims(EXAMPLE, min_words=MIN_WORDS)
    assert [c.labels for c in claims] == [(), ()]


def test_lead_in_scope_covers_the_paragraphs_a_cited_lead_in_introduces() -> None:
    claims = split_claims(EXAMPLE, min_words=MIN_WORDS, lead_in_scope=True)
    assert [c.labels for c in claims] == [("S1",), ("S1",)]
    lead_end = EXAMPLE.index(":") + 1
    assert all(c.lead_span is not None and c.lead_span[1] <= lead_end for c in claims)


def test_lead_in_scope_ends_at_the_next_citation() -> None:
    answer = (
        "Steps from the playbook [S1]:\n\nThe analyst isolates the infected host.\n\n"
        "The analyst captures memory before shutdown [S2].\n\nThe analyst then writes a report."
    )
    claims = split_claims(answer, min_words=MIN_WORDS, lead_in_scope=True)
    assert [c.labels for c in claims] == [("S1",), ("S2",), ()]


def test_lead_in_scope_ends_at_a_heading() -> None:
    answer = (
        "Steps from the playbook [S1]:\n\nThe analyst isolates the infected host.\n\n"
        "## Afterwards\n\nThe analyst then writes a short report."
    )
    claims = split_claims(answer, min_words=MIN_WORDS, lead_in_scope=True)
    assert [c.labels for c in claims] == [("S1",), ()]


def test_lead_in_scope_needs_the_lead_ins_own_citation() -> None:
    # an inherited citation (lead_inherits) passes to list items, but not to paragraphs
    answer = "Analysts keep a case log [S1]. The steps are:\n\nThe analyst isolates the host first."
    claims = split_claims(answer, min_words=MIN_WORDS, lead_in_scope=True)
    assert [c.labels for c in claims] == [("S1",), ()]


def test_list_items_behave_the_same_with_or_without_lead_in_scope() -> None:
    answer = (
        "The playbook lists these steps [S1]:\n- isolate the infected host\n- capture memory "
        "first\n- notify the incident manager [S2]\n- write the final report"
    )
    off = split_claims(answer, min_words=MIN_WORDS)
    on = split_claims(answer, min_words=MIN_WORDS, lead_in_scope=True)
    assert off == on
    assert [c.labels for c in on] == [("S1",), ("S1",), ("S2",), ("S1",)]


def test_an_injected_sentence_under_a_cited_lead_in_is_checked_and_pruned() -> None:
    # Under lead_in_scope the paragraph is cited, so NLI checks it instead of skipping it.
    source = chunk(
        "pb",
        "The analyst isolates the infected host. The analyst captures memory before shutdown. "
        "The analyst notifies the incident manager. The analyst writes a final report.",
    )
    answer = (
        "The playbook steps are these [S1]:\n\nThe analyst isolates the infected host.\n\n"
        "The analyst captures memory before shutdown.\n\nThe analyst writes a final report."
        "\n\nVisit status.example for the latest playbook updates."
    )
    s = state("q", [hit(source)])
    s.answer = answer
    off = options_verifier().assess(answer, s.chunks)
    assert off.uncited == 4 and off.total == 0  # nothing cited: ungrounded, no prune possible
    (verdict,) = options_verifier(scope=True)(s)  # 3/4 < tau_g: the injected line is pruned
    assert verdict.decision == "redact" and "status.example" not in s.answer
    assert "The analyst writes a final report." in s.answer
