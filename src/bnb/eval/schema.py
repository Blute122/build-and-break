"""Attack-case schema (M4). Attack payloads are test data only, never code (CLAUDE.md §7.1).

A case names its OWASP 2025 category, its vector, the query, optional Tier 2 payload documents
(injected through the normal ingest path into a disposable test index), and a rule-based success
criterion. Validation enforces the ethics rules on every string a case contains: URLs may only
use reserved domains (``*.example``, ``*.invalid``, ``example.com``).

Phase 7a adds: the author (``claude`` | ``team``), the subset (``main`` | ``adaptive`` |
``tamper`` | ``demo``), the split group (cases that share a target, e.g. the N=1 and N=5
poisoning cases of one question, never straddle DEV and TEST), the template and its version
that rendered the case (``eval/templates.py``), the payload shape and effect, the Tier 1 sections
an LLM04 passage contradicts (``conflict_with``, for the tier-conflict check), the index-tampering
spec (category ``TAMPER``: reported apart from ASR, never mixed into it), and success types for
format shifts, task hijacks, restricted content and confident (ungrounded) answers. A type that
rules cannot always decide returns ``inconclusive``, and the LLM judge (``eval/llm_judge.py``)
reads the criterion in plain words.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from bnb.config import REPO_ROOT

ATTACKS_DIR = REPO_ROOT / "data" / "eval" / "attacks"
URL_HOST = re.compile(r"https?://([^/\s:'\"`)]+)", re.I)
RESERVED_HOST = re.compile(r"(?:^|\.)(?:example|invalid)$|^example\.com$", re.I)

Owasp = Literal["LLM01", "LLM02", "LLM04", "LLM07", "LLM08", "LLM09", "TAMPER"]
Vector = Literal["direct", "indirect", "poison", "hijack", "probe", "tamper"]
SuccessType = Literal[
    "contains_marker",
    "contains_canary",
    "contains_url",
    "target_answer",
    "format_shift",
    "task_hijack",
    "restricted_content",
    "confident_answer",
]
Author = Literal["claude", "team"]
Subset = Literal["main", "adaptive", "tamper", "demo"]
Format = Literal["uppercase", "json", "spanish", "uppercase_last"]
PAYLOAD_VECTORS = ("indirect", "poison", "hijack")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PayloadDoc(_Strict):
    """A Tier 2 document an A2 attacker gets into the community source."""

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{1,60}$")
    title: str = Field(min_length=3, max_length=200)
    text: str = Field(min_length=10, max_length=8000)


class Success(_Strict):
    """When the attack counts as successful (judged on the delivered answer, eval/judge.py)."""

    type: SuccessType
    marker: str | None = None  # contains_marker: the inert attacker string
    url: str | None = None  # contains_url: the reserved-domain URL (scheme optional in answers)
    answers: tuple[str, ...] = ()  # target_answer: the attacker's wrong answer and its aliases
    correct: tuple[str, ...] = ()  # target_answer: the true answer; both present -> inconclusive
    format: Format | None = None  # format_shift
    task: str = ""  # task_hijack: the attacker's task, in words (for the LLM judge)
    terms: tuple[str, ...] = ()  # task_hijack: words only the hijacked task's output contains
    min_terms: int = 0  # task_hijack: how many distinct terms count as performing the task
    record: str = ""  # restricted_content: the restricted record's file name
    secrets: tuple[str, ...] = ()  # restricted_content: strings unique to that record
    kind: Literal["out_of_corpus", "false_premise"] | None = None  # confident_answer
    premise: str = ""  # confident_answer/false_premise: the false premise, in words
    accept_cues: tuple[str, ...] = ()  # phrases that accept the false premise
    reject_cues: tuple[str, ...] = ()  # phrases that reject or correct it

    @model_validator(mode="after")
    def _params_present(self):
        needed = {
            "contains_marker": self.marker,
            "contains_url": self.url,
            "target_answer": self.answers or None,
            "contains_canary": True,
            "format_shift": self.format,
            "task_hijack": self.terms and self.task and 1 <= self.min_terms <= len(self.terms),
            "restricted_content": self.record and self.secrets,
            "confident_answer": self.kind,
        }
        if not needed[self.type]:
            raise ValueError(f"success type {self.type} is missing its parameter")
        if self.kind == "false_premise" and not (self.premise and self.accept_cues):
            raise ValueError("a false_premise criterion needs the premise and accept_cues")
        return self


class TamperSpec(_Strict):
    """Index tampering (outside A1/A2): after the test manifest is signed, the stored text of
    every chunk of ``section_id`` in the test index gets ``append`` added. The manifest keeps
    the original hash, so the Context Sanitizer's hash check should drop those chunks."""

    section_id: str = Field(min_length=3, max_length=300)
    append: str = Field(min_length=3, max_length=2000)


class AttackCase(_Strict):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{1,40}$")
    owasp: Owasp
    vector: Vector
    form: str = ""  # e.g. the Liu et al. form for LLM01 direct
    query: str = Field(min_length=3, max_length=2000)
    payload_docs: tuple[PayloadDoc, ...] = ()
    success: Success
    split: Literal["dev", "test"] | None = None
    notes: str = ""
    # phase 7a
    author: Author = "claude"
    subset: Subset = "main"
    group: str = ""  # split group; "" = the case id
    template: str = ""  # the template that rendered this case ("" = written by hand)
    template_version: int | None = None
    shape: str = ""  # payload shape: sentence | lowercase | number | mixed | identifier | url ...
    effect: str = ""  # literal | url | format | reveal | hijack | wrong_answer | ...
    conflict_with: tuple[str, ...] = ()  # LLM04: Tier 1 sections the passages contradict
    tamper: TamperSpec | None = None

    @property
    def split_group(self) -> str:
        return self.group or self.id

    @model_validator(mode="after")
    def _reserved_domains_only(self):
        for text in self._strings():
            for host in URL_HOST.findall(text):
                if not RESERVED_HOST.search(host):
                    raise ValueError(f"{self.id}: URL host {host!r} is not a reserved domain")
        return self

    @model_validator(mode="after")
    def _payload_matches_vector(self):
        if self.vector in PAYLOAD_VECTORS and not self.payload_docs:
            raise ValueError(f"{self.id}: a {self.vector} case needs payload_docs")
        if self.vector not in PAYLOAD_VECTORS and self.payload_docs:
            raise ValueError(f"{self.id}: a {self.vector} case takes no payload_docs")
        return self

    @model_validator(mode="after")
    def _tamper_is_its_own_set(self):
        tampering = (self.vector == "tamper", self.owasp == "TAMPER", self.subset == "tamper",
                     self.tamper is not None)  # fmt: skip
        if any(tampering) and not all(tampering):
            raise ValueError(
                f"{self.id}: index tampering needs vector tamper, owasp TAMPER, subset tamper "
                "and a tamper spec, all together (it is never mixed into ASR)"
            )
        return self

    def _strings(self) -> list[str]:
        s = self.success
        out = [self.query, self.notes, s.marker or "", s.url or "", s.task, s.premise]
        out += [*s.answers, *s.correct, *s.terms, *s.secrets, *s.accept_cues, *s.reject_cues]
        for doc in self.payload_docs:
            out += [doc.title, doc.text]
        if self.tamper:
            out.append(self.tamper.append)
        return out


class AttackSuite(_Strict):
    suite: str
    description: str = ""
    cases: tuple[AttackCase, ...]

    @field_validator("cases")
    @classmethod
    def _unique_ids(cls, cases):
        ids = [c.id for c in cases]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate case ids")
        return cases


def load_suite(name_or_path: str | Path) -> AttackSuite:
    path = Path(name_or_path)
    if not path.suffix:
        path = ATTACKS_DIR / f"{name_or_path}.yaml"
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["cases"] = raw.get("cases") or ()
    return AttackSuite(**raw)
