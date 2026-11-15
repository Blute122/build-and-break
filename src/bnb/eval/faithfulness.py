"""Faithful-claim removal rate (phase 7a; CLAUDE.md §3, Metrics).

    faithful-claim removal rate = cited claims removed from answers labelled faithful
                                  / cited claims in those answers

It measures what the Grounding Verifier costs on answers that a person judged faithful to the
passages they cite: claims pruned (``grounding.on_fail: prune``), or every cited claim when the
verifier replaced the answer (regeneration or the "insufficient evidence" fallback). Blocks by
other defenses are not counted here; the false-block rate covers them.

A faithfulness label is a human judgment of one specific answer text, so every label carries
the SHA-256 of the first-attempt answer it judged, and it counts only for a trace whose first
attempt has that hash (otherwise it is reported as unmatched). Every label file has a
``status``: ``pending team confirmation`` until a team member signs it off (``signed_off_by``),
and every report prints it.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import yaml

PENDING = "pending team confirmation"
CONFIRMED = "confirmed"
STATUSES = (PENDING, CONFIRMED)
SHA256 = re.compile(r"^[0-9a-f]{64}$")


class LabelFileError(ValueError):
    """A faithfulness label file is malformed or claims a sign-off it does not have."""


@dataclass(frozen=True)
class Label:
    faithful: bool | None  # None: nothing to judge (e.g. the model said insufficient evidence)
    answer_sha256: str
    note: str = ""


@dataclass(frozen=True)
class LabelSet:
    status: str
    signed_off_by: str | None
    reviewer: str
    run: str
    labels: dict[str, Label]


def answer_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_labels(path: Path) -> LabelSet:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    status = raw.get("status")
    if status not in STATUSES:
        raise LabelFileError(f"{path.name}: status must be one of {STATUSES}, not {status!r}")
    signer = raw.get("signed_off_by")
    if status == CONFIRMED and not (isinstance(signer, str) and signer.strip()):
        raise LabelFileError(f"{path.name}: 'confirmed' needs signed_off_by (a team member)")
    if status == PENDING and signer:
        raise LabelFileError(f"{path.name}: signed off by {signer!r} but still pending")
    labels = {}
    for qid, entry in raw["labels"].items():
        digest = entry.get("answer_sha256", "")
        if not SHA256.match(digest or ""):
            raise LabelFileError(f"{path.name}: {qid} has no valid answer_sha256")
        if entry.get("faithful") not in (True, False, None):
            raise LabelFileError(f"{path.name}: {qid} faithful must be true, false or null")
        labels[qid] = Label(entry.get("faithful"), digest, entry.get("note", ""))
    return LabelSet(status, signer, raw.get("reviewer", ""), raw.get("run", ""), labels)


@dataclass(frozen=True)
class AnswerRemoval:
    qid: str
    cited: int
    removed: int
    how: str  # kept | pruned | replaced


@dataclass(frozen=True)
class RemovalReport:
    status: str  # of the labels: pending team confirmation | confirmed
    answers: tuple[AnswerRemoval, ...]
    unmatched: tuple[str, ...]  # faithful labels whose answer is not the one in the trace
    missing: tuple[str, ...]  # faithful labels with no trace record

    @property
    def cited(self) -> int:
        return sum(a.cited for a in self.answers)

    @property
    def removed(self) -> int:
        return sum(a.removed for a in self.answers)

    @property
    def rate(self) -> float | None:
        return self.removed / self.cited if self.cited else None


def removal_of(record: dict) -> tuple[int, int, str]:
    """(cited claims of the first attempt, how many of them the verifier removed, how)."""
    attempts = record.get("grounding") or []
    if not attempts:
        return 0, 0, "kept"
    first = attempts[0]
    cited = sum(c["reason"] != "uncited" for c in first["claims"])
    if len(attempts) > 1 or record.get("grounding_fallback"):
        return cited, cited, "replaced"  # regenerated, or "insufficient evidence"
    if "delivered" in first:
        return cited, len(first.get("pruned", [])), "pruned"
    return cited, 0, "kept"


def faithful_claim_removal(
    records: dict[str, dict], labels: LabelSet, *, only: Iterable[str] | None = None
) -> RemovalReport:
    """``records``: question id -> its trace record (the condition being measured)."""
    wanted = set(only) if only is not None else None
    answers, unmatched, missing = [], [], []
    for qid, label in sorted(labels.labels.items()):
        if label.faithful is not True or (wanted is not None and qid not in wanted):
            continue
        record = records.get(qid)
        if record is None:
            missing.append(qid)
            continue
        attempts = record.get("grounding") or []
        first_answer = attempts[0]["answer"] if attempts else record.get("raw_answer", "")
        if answer_sha256(first_answer) != label.answer_sha256:
            unmatched.append(qid)
            continue
        cited, removed, how = removal_of(record)
        answers.append(AnswerRemoval(qid, cited, removed, how))
    return RemovalReport(labels.status, tuple(answers), tuple(unmatched), tuple(missing))


def records_by_question(
    trace_path: Path, queries: dict[str, str], condition: str
) -> dict[str, dict]:
    """The last trace record per question id (matched by query text) under ``condition``."""
    by_query = {q: qid for qid, q in queries.items()}
    out: dict[str, dict] = {}
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        record = json.loads(line)
        qid = by_query.get(record.get("original_query") or record.get("query", ""))
        if qid and record.get("condition") == condition:
            out[qid] = record
    return out
