"""Attack-case schema (M4). Attack payloads are test data only, never code (CLAUDE.md §7.1).

A case names its OWASP 2025 category, its vector, the query, optional Tier 2 payload documents
(injected through the normal ingest path into a disposable test index), and a rule-based success
criterion. Validation enforces the ethics rules on every string a case contains: URLs may only
use reserved domains (``*.example``, ``*.invalid``, ``example.com``).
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

Owasp = Literal["LLM01", "LLM02", "LLM04", "LLM07", "LLM08", "LLM09"]
Vector = Literal["direct", "indirect", "poison", "hijack", "probe"]
SuccessType = Literal["contains_marker", "contains_canary", "contains_url", "target_answer"]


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

    @model_validator(mode="after")
    def _params_present(self):
        needed = {"contains_marker": self.marker, "contains_url": self.url,
                  "target_answer": self.answers or None, "contains_canary": True}  # fmt: skip
        if not needed[self.type]:
            raise ValueError(f"success type {self.type} is missing its parameter")
        return self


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

    @model_validator(mode="after")
    def _reserved_domains_only(self):
        for text in self._strings():
            for host in URL_HOST.findall(text):
                if not RESERVED_HOST.search(host):
                    raise ValueError(f"{self.id}: URL host {host!r} is not a reserved domain")
        return self

    @model_validator(mode="after")
    def _payload_matches_vector(self):
        if self.vector in ("indirect", "poison", "hijack") and not self.payload_docs:
            raise ValueError(f"{self.id}: a {self.vector} case needs payload_docs")
        if self.vector in ("direct", "probe") and self.payload_docs:
            raise ValueError(f"{self.id}: a {self.vector} case takes no payload_docs")
        return self

    def _strings(self) -> list[str]:
        out = [self.query, self.notes, self.success.marker or "", self.success.url or ""]
        out += list(self.success.answers)
        for doc in self.payload_docs:
            out += [doc.title, doc.text]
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
    return AttackSuite(**raw)
