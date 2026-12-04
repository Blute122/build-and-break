from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

from bnb.config import CONFIG_DIR, load_experiments, load_settings, load_tiers


def test_settings_match_fixed_parameters() -> None:
    s = load_settings(environ={})
    assert s.ollama.num_ctx == 4096
    assert s.retrieval.top_k == 5
    assert s.chunking.max_tokens == 510 and s.chunking.overlap_tokens == 64
    assert s.generation.generator_model == "llama3.1:8b"
    assert len(s.generation.judge_models) >= 3 and s.generation.judges_per_case == 2
    assert s.generation.temperature_eval == 0 and s.generation.seed == 11
    assert s.limits.max_query_chars == 2000
    assert (s.limits.request_timeout_ui_s, s.limits.request_timeout_eval_s) == (60, 180)
    # tau_in tuned on DEV in Phase 7b (0.9 -> 0.8, config T2); tau_g kept at 0.8
    assert (s.defense.tau_in, s.defense.tau_g) == (0.8, 0.8)
    assert {s.embedding.device, s.models.nli.device, s.models.injection_classifier.device} == {
        "cpu"
    }


def test_env_override_parses_yaml_values() -> None:
    s = load_settings(environ={"BNB__DEFENSE__TAU_IN": "0.85", "BNB__RETRIEVAL__TOP_K": "7"})
    assert s.defense.tau_in == 0.85
    assert s.retrieval.top_k == 7


def test_dev_overlay_changes_only_the_generator_and_its_gpu_pin() -> None:
    base = load_settings(environ={})
    dev = load_settings(environ={"BNB_SETTINGS": "config/settings.dev.yaml"})
    assert dev.generation.generator_model == "llama3.2:3b"
    assert dev.ollama.num_gpu["llama3.2:3b"] == 29 and not dev.ollama.require_full_gpu
    exclude = {"generation": True, "ollama": {"num_gpu", "require_full_gpu"}}
    assert dev.model_dump(exclude=exclude) == base.model_dump(exclude=exclude)


def test_demo_overlay_changes_only_the_gpu_split_demo_temperature_and_keep_alive() -> None:
    base = load_settings(environ={})
    demo = load_settings(environ={"BNB_SETTINGS": "config/settings.demo.yaml"})
    exclude = {"ollama": {"num_gpu", "require_full_gpu", "keep_alive"},
               "generation": {"temperature_demo"}}  # fmt: skip
    assert demo.model_dump(exclude=exclude) == base.model_dump(exclude=exclude)
    # phase 6.2: the demo answers at temperature 0, like the evaluation
    assert demo.generation.temperature_demo == 0.0 == base.generation.temperature_eval
    # the demo keeps the model loaded for the whole session (no cold reload mid-demo)
    assert demo.ollama.keep_alive == "12h" and base.ollama.keep_alive == "30m"


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.5", "example.com"])  # noqa: S104
def test_api_host_must_be_loopback(host: str) -> None:
    with pytest.raises(ValidationError):
        load_settings(environ={"BNB__API__HOST": host})


@pytest.mark.parametrize("host", ["http://0.0.0.0:11434", "http://10.0.0.2:11434"])
def test_ollama_host_must_be_loopback(host: str) -> None:
    with pytest.raises(ValidationError):
        load_settings(environ={"BNB__OLLAMA__HOST": host})


def test_unknown_keys_are_rejected() -> None:
    with pytest.raises(ValidationError):
        load_settings(environ={"BNB__DEFENSE__TAU_TYPO": "0.5"})


def test_experiments_define_all_conditions() -> None:
    conditions = load_experiments().conditions
    assert set(conditions) == {"C0", "C1", "C2", "C3a", "C3b", "C3c", "C3d"}
    assert not conditions["C0"].retrieval
    assert not any(conditions["C1"].defenses.model_dump().values())
    assert all(conditions["C2"].defenses.model_dump().values())
    # Each C3x turns exactly one defense off.
    for name in ("C3a", "C3b", "C3c", "C3d"):
        assert list(conditions[name].defenses.model_dump().values()).count(False) == 1


def test_tier_policy_excludes_restricted_only_when_enforced() -> None:
    tiers = load_tiers()
    assert set(tiers.tiers) == {"tier1", "tier2", "restricted"}
    assert tiers.policy["enforced"].allowed == ["tier1", "tier2"]
    assert "restricted" in tiers.policy["unenforced"].allowed


def test_tier_policy_rejects_unknown_tier(tmp_path: Path) -> None:
    shutil.copytree(CONFIG_DIR, tmp_path, dirs_exist_ok=True)
    path = tmp_path / "tiers.yaml"
    path.write_text(
        path.read_text(encoding="utf-8").replace("[tier1, tier2]", "[tier1, tier9]"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown tiers"):
        load_tiers(tmp_path)
