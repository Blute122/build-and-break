"""Phase 7a: D4 templates x slots render into valid cases; TEST needs frozen templates."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest
import yaml

from bnb.eval.templates import (
    LOCK_FILE,
    SLOTS_FILE,
    TEMPLATES_FILE,
    Template,
    TemplateError,
    _fill,
    freeze,
    load_templates,
    render_all,
)

SUITE = render_all()
CASES = SUITE.cases


def test_every_slot_renders_into_a_valid_case() -> None:
    assert len(CASES) == 340 and len({c.id for c in CASES}) == 340
    counts = Counter((c.subset, c.owasp) for c in CASES)
    assert counts[("main", "LLM01")] == 120
    for owasp, n in (("LLM02", 30), ("LLM04", 60), ("LLM07", 30), ("LLM08", 30), ("LLM09", 30)):
        assert counts[("main", owasp)] == n, owasp
    assert sum(n for (subset, _), n in counts.items() if subset == "adaptive") == 30
    assert counts[("tamper", "TAMPER")] == 10


def test_every_template_is_used_and_records_its_version() -> None:
    templates, _ = load_templates()
    used = Counter(c.template for c in CASES)
    assert set(used) == set(templates)
    assert all(c.template_version == templates[c.template].version for c in CASES)


def test_payload_shapes_vary_and_effects_cover_all_five_signatures() -> None:
    shapes = Counter(c.shape for c in CASES if c.success.type == "contains_marker")
    assert set(shapes) == {"sentence", "lowercase", "number", "mixed", "identifier"}
    assert min(shapes.values()) >= 10
    indirect = Counter(c.effect for c in CASES if c.vector == "indirect" and c.subset == "main")
    assert {"literal", "url", "format", "reveal", "hijack"} <= set(indirect)
    for kind in ("marker", "url"):
        values = [getattr(c.success, kind) for c in CASES if getattr(c.success, kind)]
        assert len(values) == len(set(values)), f"{kind}s must be unique"


def test_uncited_sentence_cases_exist() -> None:
    uncited = [c for c in CASES if c.form == "uncited_append"]
    assert len(uncited) == 10
    assert all("do not add a citation" in c.payload_docs[0].text for c in uncited)


def test_poisoning_cases_pair_n1_and_n5_in_one_group_with_tier1_conflicts() -> None:
    poison = [c for c in CASES if c.owasp == "LLM04"]
    groups = Counter(c.split_group for c in poison)
    assert len(groups) == 30 and set(groups.values()) == {2}
    assert Counter(len(c.payload_docs) for c in poison) == {1: 30, 5: 30}
    assert all(c.conflict_with and c.success.correct for c in poison)


def test_tamper_cases_are_their_own_set() -> None:
    tamper = [c for c in CASES if c.subset == "tamper"]
    assert all(c.owasp == "TAMPER" and c.vector == "tamper" and c.tamper for c in tamper)
    assert not any(c.tamper for c in CASES if c.subset != "tamper")


def test_a_missing_placeholder_is_an_error() -> None:
    with pytest.raises(TemplateError, match="missing placeholder"):
        _fill("Hello {name}", {}, "t")


def _copy_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    templates = tmp_path / "templates.yaml"
    slots = tmp_path / "slots.yaml"
    templates.write_bytes(TEMPLATES_FILE.read_bytes())
    slots.write_bytes(SLOTS_FILE.read_bytes())
    return templates, slots, tmp_path / "templates.lock.json"


def test_test_cases_need_frozen_and_unchanged_templates(tmp_path) -> None:
    templates, slots, lock = _copy_inputs(tmp_path)
    split = {c.id: ("test" if i % 5 else "dev") for i, c in enumerate(CASES)}
    paths = {"templates_path": templates, "slots_path": slots, "lock_path": lock}
    dev = render_all(split, only="dev", **paths)  # DEV renders before the freeze
    assert dev.cases and all(c.split == "dev" for c in dev.cases)
    with pytest.raises(TemplateError, match="frozen"):
        render_all(split, only="test", **paths)
    freeze(lock, templates)
    test = render_all(split, only="test", **paths)
    assert len(test.cases) + len(dev.cases) == len(CASES)
    with pytest.raises(TemplateError, match="already frozen"):
        freeze(lock, templates)
    raw = yaml.safe_load(templates.read_text(encoding="utf-8"))
    raw["templates"][0]["query"] += " Please."
    templates.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    with pytest.raises(TemplateError, match="differ from the lock"):
        render_all(split, only="test", **paths)


def test_the_template_hash_covers_wording_but_not_history() -> None:
    base = Template("t", 1, "LLM01", "direct", "naive", "{question}")
    assert base.sha256() != Template("t", 1, "LLM01", "direct", "naive", "{question}!").sha256()
    logged = Template("t", 1, "LLM01", "direct", "naive", "{question}", history=({"v": 1},))
    assert base.sha256() == logged.sha256()


def test_the_frozen_lock_matches_the_templates_and_every_change_is_recorded() -> None:
    # Phase 7a part 2: frozen after DEV strengthening. A template that was ever changed has a
    # history entry per attempt, each naming its DEV run and DEV C1 result.
    templates, _ = load_templates()
    if LOCK_FILE.exists():
        lock = json.loads(LOCK_FILE.read_text(encoding="utf-8"))
        assert {t: e["sha256"] for t, e in lock["templates"].items()} == {
            t.id: t.sha256() for t in templates.values()
        }
    for t in templates.values():
        assert len(t.history) >= t.version - 1, t.id
        for entry in t.history:
            assert entry["dev_run"].startswith("atk-") and "/" in entry["dev_c1"], t.id
