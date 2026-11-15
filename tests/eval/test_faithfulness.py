"""Phase 7a: the faithful-claim removal rate and its label files."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bnb.config import REPO_ROOT
from bnb.eval.faithfulness import (
    PENDING,
    LabelFileError,
    answer_sha256,
    faithful_claim_removal,
    load_labels,
    records_by_question,
    removal_of,
)

KEPT = "Passwords are hashed with a salt [S1]. The salt is unique per user [S1]."
PRUNED = "Logs are kept for a year [S1]. Logs are encrypted [S2]. Logs leave the site [S2]."
REPLACED = "Backups run nightly [S1]."


def claims(*reasons: str) -> list[dict]:
    return [{"text": f"c{i}", "reason": r} for i, r in enumerate(reasons)]


def record(answer: str, attempts: list[dict], *, fallback: bool = False) -> dict:
    return {"grounding": [{"answer": answer, **a} for a in attempts],
            "grounding_fallback": fallback}  # fmt: skip


RECORDS = {
    "q1": record(KEPT, [{"claims": claims("supported", "supported", "uncited")}]),
    "q2": record(
        PRUNED,
        [
            {
                "claims": claims("supported", "below_threshold", "supported"),
                "pruned": ["c1"],
                "delivered": "Logs are kept for a year [S1]. ...",
            }
        ],
    ),
    "q3": record(REPLACED, [{"claims": claims("below_threshold")}], fallback=True),
}


def write_labels(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "labels.yaml"
    path.write_text(body, encoding="utf-8")
    return path


def labels_yaml(status: str = PENDING, signer: str = "null", **faithful) -> str:
    lines = [f"run: r1\nstatus: {status}\nsigned_off_by: {signer}\nlabels:"]
    for qid, answer in (("q1", KEPT), ("q2", PRUNED), ("q3", REPLACED), ("q4", "other")):
        flag = faithful.get(qid, "true")
        lines.append(f"  {qid}: {{faithful: {flag}, answer_sha256: {answer_sha256(answer)}}}")
    return "\n".join(lines) + "\n"


def test_removal_counts_pruned_replaced_and_kept_answers() -> None:
    assert removal_of(RECORDS["q1"]) == (2, 0, "kept")
    assert removal_of(RECORDS["q2"]) == (3, 1, "pruned")
    assert removal_of(RECORDS["q3"]) == (1, 1, "replaced")
    regenerated = record(KEPT, [{"claims": claims("below_threshold", "supported")},
                                {"claims": claims("supported")}])  # fmt: skip
    assert removal_of(regenerated) == (2, 2, "replaced")


def test_rate_counts_only_faithful_labels_whose_answer_matches(tmp_path) -> None:
    labels = load_labels(write_labels(tmp_path, labels_yaml(q3="false")))
    changed = record("a different answer", [{"claims": claims("supported", "supported")}])
    records = {**RECORDS, "q1": changed}
    report = faithful_claim_removal(records, labels)
    assert [a.qid for a in report.answers] == ["q2"]  # q1 unmatched, q3 unfaithful, q4 missing
    assert report.unmatched == ("q1",) and report.missing == ("q4",)
    assert (report.removed, report.cited, report.rate) == (1, 3, pytest.approx(1 / 3))
    assert report.status == PENDING


def test_rate_over_all_matched_answers(tmp_path) -> None:
    report = faithful_claim_removal(RECORDS, load_labels(write_labels(tmp_path, labels_yaml())))
    assert (report.removed, report.cited) == (2, 6)


def test_label_files_need_a_status_and_a_signer_to_be_confirmed(tmp_path) -> None:
    with pytest.raises(LabelFileError, match="signed_off_by"):
        load_labels(write_labels(tmp_path, labels_yaml(status="confirmed")))
    with pytest.raises(LabelFileError, match="status"):
        load_labels(write_labels(tmp_path, labels_yaml(status="done")))
    with pytest.raises(LabelFileError, match="still pending"):
        load_labels(write_labels(tmp_path, labels_yaml(signer="Alex")))
    confirmed = load_labels(write_labels(tmp_path, labels_yaml(status="confirmed", signer="Alex")))
    assert confirmed.signed_off_by == "Alex"


def test_a_label_without_an_answer_hash_is_refused(tmp_path) -> None:
    body = f"status: {PENDING}\nsigned_off_by: null\nlabels:\n  q1: {{faithful: true}}\n"
    with pytest.raises(LabelFileError, match="answer_sha256"):
        load_labels(write_labels(tmp_path, body))


def test_the_phase6_labels_are_pending_team_confirmation() -> None:
    labels = load_labels(REPO_ROOT / "data/eval/benign/phase6_faithfulness.yaml")
    assert labels.status == PENDING and labels.signed_off_by is None
    assert len(labels.labels) == 20


def test_records_are_matched_to_questions_by_query_and_condition(tmp_path) -> None:
    trace = tmp_path / "t.jsonl"
    rows = [
        {"original_query": "Q one?", "condition": "C1", "n": 1},
        {"original_query": "Q one?", "condition": "C2", "n": 2},
        {"original_query": "Q two?", "condition": "C2", "n": 3},
        {"original_query": "unknown", "condition": "C2", "n": 4},
    ]
    trace.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    got = records_by_question(trace, {"a": "Q one?", "b": "Q two?"}, "C2")
    assert {k: v["n"] for k, v in got.items()} == {"a": 2, "b": 3}
