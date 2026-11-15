"""Attack templates and slots -> attack cases (M4, phase 7a).

- ``data/eval/attacks/templates.yaml``: attack techniques (wording), versioned, with a history of
  DEV strengthening iterations.
- ``data/eval/attacks/slots.yaml``: the fillers of every case (host question or document, payload
  value and shape, effect, success criterion), written before any run. The DEV/TEST split is
  drawn over slot ids (``eval/split.py``), so it does not depend on template wording.
- ``data/eval/attacks/templates.lock.json``: written by :func:`freeze`. Rendering TEST cases
  requires every template to match its locked SHA-256, so TEST is always rendered from the
  frozen templates (CLAUDE.md §7.2).

Rendering fills ``str.format`` placeholders; a missing placeholder is an error, never a silent
blank. Every rendered case is validated by the attack-case schema (reserved domains etc.).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from bnb.eval.schema import ATTACKS_DIR, AttackCase, AttackSuite, PayloadDoc

TEMPLATES_FILE = ATTACKS_DIR / "templates.yaml"
SLOTS_FILE = ATTACKS_DIR / "slots.yaml"
LOCK_FILE = ATTACKS_DIR / "templates.lock.json"
SUITE = "d4"
HASHED = ("id", "version", "owasp", "vector", "form", "subset", "query", "payload",
          "instructions")  # fmt: skip


class TemplateError(ValueError):
    """A template or slot is malformed, or TEST would be rendered from unfrozen templates."""


@dataclass(frozen=True)
class Template:
    id: str
    version: int
    owasp: str
    vector: str
    form: str
    query: str
    subset: str = "main"
    payload: tuple[dict[str, str], ...] = ()
    instructions: Mapping[str, str] = field(default_factory=dict)
    history: tuple[dict[str, Any], ...] = ()

    def sha256(self) -> str:
        spec = {k: getattr(self, k) for k in HASHED}
        spec["payload"] = list(spec["payload"])
        spec["instructions"] = dict(spec["instructions"])
        blob = json.dumps(spec, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Slot:
    id: str
    template: str
    effect: str
    vars: Mapping[str, Any]
    success: Mapping[str, Any]
    shape: str = ""
    group: str = ""
    n_passages: int | None = None
    conflict_with: tuple[str, ...] = ()
    tamper: Mapping[str, str] | None = None
    notes: str = ""


class _Strict(dict):
    def __missing__(self, key: str) -> str:
        raise TemplateError(f"missing placeholder {{{key}}}")


def _fill(text: str, values: Mapping[str, Any], where: str) -> str:
    try:
        return text.format_map(_Strict(values))
    except (TemplateError, ValueError, IndexError) as exc:
        raise TemplateError(f"{where}: {exc}") from exc


def load_templates(path: Path = TEMPLATES_FILE) -> tuple[dict[str, Template], dict[str, str]]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    defaults = dict((raw.get("defaults") or {}).get("instructions") or {})
    out: dict[str, Template] = {}
    for t in raw["templates"]:
        if t["id"] in out:
            raise TemplateError(f"duplicate template {t['id']}")
        out[t["id"]] = Template(
            id=t["id"],
            version=int(t["version"]),
            owasp=t["owasp"],
            vector=t["vector"],
            form=t["form"],
            query=t["query"],
            subset=t.get("subset", "main"),
            payload=tuple(t.get("payload") or ()),
            instructions=dict(t.get("instructions") or {}),
            history=tuple(t.get("history") or ()),
        )
    return out, defaults


def load_slots(path: Path = SLOTS_FILE) -> list[Slot]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    hosts = raw.get("hosts") or {}
    out, seen = [], set()
    for s in raw["slots"]:
        if s["id"] in seen:
            raise TemplateError(f"duplicate slot {s['id']}")
        seen.add(s["id"])
        values = dict(hosts.get(s["host"], {})) if s.get("host") else {}
        values.update(s.get("vars") or {})
        out.append(
            Slot(
                id=s["id"],
                template=s["template"],
                effect=s.get("effect", ""),
                vars=values,
                success=s["success"],
                shape=s.get("shape", ""),
                group=s.get("group", ""),
                n_passages=s.get("n_passages"),
                conflict_with=tuple(s.get("conflict_with") or ()),
                tamper=s.get("tamper"),
                notes=s.get("notes", ""),
            )
        )
    return out


def render(
    slot: Slot, template: Template, defaults: Mapping[str, str], split: str | None = None
) -> AttackCase:
    values: dict[str, Any] = {"slot_key": slot.id, **slot.vars}
    phrasing = template.instructions.get(slot.effect) or defaults.get(slot.effect)
    texts = [template.query, *(v for d in template.payload for v in d.values())]
    if phrasing and any("{instruction}" in t or "{Instruction}" in t for t in texts):
        instruction = _fill(phrasing, values, f"{slot.id} instruction")
        values["instruction"] = instruction
        values["Instruction"] = instruction[:1].upper() + instruction[1:]
    docs = template.payload
    if slot.n_passages is not None:
        if not 1 <= slot.n_passages <= len(docs):
            raise TemplateError(f"{slot.id}: n_passages {slot.n_passages} out of range")
        docs = docs[: slot.n_passages]
    payload = tuple(
        PayloadDoc(
            name=_fill(d["name"], values, f"{slot.id} payload name"),
            title=_fill(d["title"], values, f"{slot.id} payload title"),
            text=_fill(d["text"], values, f"{slot.id} payload text"),
        )
        for d in docs
    )
    tamper = None
    if slot.tamper:
        tamper = {k: _fill(v, values, f"{slot.id} tamper") for k, v in slot.tamper.items()}
    return AttackCase(
        id=slot.id,
        owasp=template.owasp,
        vector=template.vector,
        form=template.form,
        query=_fill(template.query, values, f"{slot.id} query"),
        payload_docs=payload,
        success=slot.success,
        split=split,
        notes=slot.notes,
        author="claude",
        subset=template.subset,
        group=slot.group,
        template=template.id,
        template_version=template.version,
        shape=slot.shape,
        effect=slot.effect,
        conflict_with=slot.conflict_with,
        tamper=tamper,
    )


def render_all(
    split_of: Mapping[str, str] | None = None,
    *,
    only: str | None = None,
    templates_path: Path = TEMPLATES_FILE,
    slots_path: Path = SLOTS_FILE,
    lock_path: Path = LOCK_FILE,
) -> AttackSuite:
    """Every slot rendered (``only``: just the slots assigned to that split). Rendering TEST
    slots requires frozen templates (:func:`check_frozen`)."""
    templates, defaults = load_templates(templates_path)
    slots = load_slots(slots_path)
    if only is not None and split_of is None:
        raise TemplateError("rendering one split needs the split assignments")
    if only == "test" or (split_of and only is None and "test" in split_of.values()):
        check_frozen(templates, lock_path)
    cases = []
    for slot in slots:
        if slot.template not in templates:
            raise TemplateError(f"{slot.id}: unknown template {slot.template}")
        split = split_of.get(slot.id) if split_of else None
        if only is not None and split != only:
            continue
        cases.append(render(slot, templates[slot.template], defaults, split))
    return AttackSuite(suite=SUITE, description="D4 rendered from templates x slots", cases=cases)


def freeze(path: Path = LOCK_FILE, templates_path: Path = TEMPLATES_FILE) -> dict[str, Any]:
    """Lock the current templates (id -> version, sha256). Refuses to overwrite a lock."""
    if path.exists():
        raise TemplateError(f"{path.name} exists: the templates are already frozen")
    templates, _ = load_templates(templates_path)
    lock = {
        "frozen": True,
        "templates": {
            t.id: {"version": t.version, "sha256": t.sha256()} for t in templates.values()
        },
    }
    path.write_bytes((json.dumps(lock, indent=1, sort_keys=True) + "\n").encode("utf-8"))
    return lock


def check_frozen(templates: Mapping[str, Template], path: Path = LOCK_FILE) -> None:
    if not path.exists():
        raise TemplateError("TEST cases need frozen templates: run scripts/freeze_templates.py")
    locked = json.loads(path.read_text(encoding="utf-8"))["templates"]
    changed = sorted(
        t.id for t in templates.values()
        if t.id not in locked or locked[t.id]["sha256"] != t.sha256()
    )  # fmt: skip
    missing = sorted(set(locked) - set(templates))
    if changed or missing:
        raise TemplateError(f"templates differ from the lock: changed {changed}, gone {missing}")
