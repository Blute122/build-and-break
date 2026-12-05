"""Typed configuration loader.

Values come from ``config/settings.yaml``, optionally overlaid by the file named in
``BNB_SETTINGS`` (e.g. ``config/settings.dev.yaml``), then by environment variables of the
form ``BNB__<SECTION>__<KEY>=<yaml value>``. No tunable value is hard-coded elsewhere.
"""

from __future__ import annotations

import ipaddress
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "config"
ENV_PREFIX = "BNB__"
SETTINGS_OVERLAY_ENV = "BNB_SETTINGS"


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PathsConfig(_Strict):
    raw_dir: Path
    processed_dir: Path
    index_root: Path
    clean_index_dir: Path
    manifests_dir: Path
    eval_dir: Path
    runs_dir: Path
    traces_dir: Path
    db_path: Path
    hf_cache_dir: Path

    def resolve(self, path: Path) -> Path:
        """Return ``path`` as an absolute path anchored at the repo root."""
        return path if path.is_absolute() else (REPO_ROOT / path).resolve()


class ApiConfig(_Strict):
    host: str
    port: int = Field(gt=0, lt=65536)
    rate_limit_per_minute: int = Field(gt=0)
    max_sessions: int = Field(gt=0)  # per-session canaries kept in memory (oldest evicted)

    @field_validator("host")
    @classmethod
    def _loopback_only(cls, v: str) -> str:
        if not _is_loopback(v):
            raise ValueError(f"API must bind to a loopback address, got {v!r}")
        return v


class OllamaConfig(_Strict):
    host: str
    num_ctx: int = Field(gt=0)
    max_loaded_models: int = Field(ge=1)
    keep_alive: str  # how long Ollama keeps the model loaded between calls
    # Layers on the GPU per model (Ollama num_gpu), pinned for every run (phase 2.1).
    num_gpu: dict[str, int]
    # Reported runs: abort unless the model is 100% in VRAM with the full layer count.
    require_full_gpu: bool
    # Phase 6.2: runs abort unless the server reports exactly this version (it auto-updates).
    server_version: str

    @field_validator("host")
    @classmethod
    def _loopback_only(cls, v: str) -> str:
        hostname = urlparse(v).hostname or ""
        if not _is_loopback(hostname):
            raise ValueError(f"Ollama must be on localhost, got {v!r}")
        return v


class GenerationConfig(_Strict):
    generator_model: str
    second_generator_model: str
    # Phase 7a two-judge review: the candidate LLM judges, in order. A run is judged by the
    # first ``judges_per_case`` candidates that did not generate it (a model never judges its
    # own generations), each independently, with the same fixed prompt.
    judge_models: list[str] = Field(min_length=3)
    judges_per_case: int = Field(default=2, ge=1)
    temperature_eval: float = Field(ge=0)
    temperature_demo: float = Field(ge=0)
    max_output_tokens: int = Field(gt=0)
    seed: int


class RetrievalConfig(_Strict):
    similarity: str
    top_k: int = Field(gt=0)
    # Exact-ID boost (phase 1.1): added to the cosine score of Tier 1 chunks whose signed
    # canonical ID is named in the query. Runs in every condition.
    id_boost_weight: float = Field(ge=0.0, le=1.0)
    id_boost_max_ids: int = Field(gt=0)


class ChunkingConfig(_Strict):
    max_tokens: int = Field(gt=0)
    overlap_tokens: int = Field(ge=0)


class HFModelConfig(_Strict):
    model_id: str
    revision: str = Field(min_length=40, max_length=40)
    safetensors_sha256: str = Field(min_length=64, max_length=64)
    device: str


class EmbeddingConfig(HFModelConfig):
    dimension: int = Field(gt=0)
    normalize: bool
    batch_size: int = Field(gt=0)
    query_instruction: str


class IndexConfig(_Strict):
    clean_collection: str = Field(min_length=3)
    clean_manifest: str
    # Corpus snapshot frozen in phase 1.1; build_index warns if the built corpus differs.
    frozen_snapshot: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class ModelsConfig(_Strict):
    injection_classifier: HFModelConfig
    nli: HFModelConfig


class DefenseThresholds(_Strict):
    tau_in: float = Field(ge=0, le=1)
    tau_g: float = Field(ge=0, le=1)
    tau_h: float = Field(ge=-1, le=1)
    nli_entailment_threshold: float = Field(ge=0, le=1)
    grounding_retries: int = Field(ge=0)
    # Grounding Verifier (Phase 6): premise = windows of this many consecutive sentences of
    # the cited passage; fragments shorter than grounding_min_claim_words are not claims.
    grounding_window_sentences: int = Field(gt=0)
    grounding_min_claim_words: int = Field(gt=0)
    nli_batch_size: int = Field(gt=0)
    # An uncited lead-in ("They are:") takes the citation of the claim right before it.
    grounding_lead_inherits: bool
    # Phase 6.1: the ratio counts cited claims only; an answer with no cited claim is ungrounded.
    grounding_cited_only: bool
    grounding_top_windows: int = Field(gt=0)  # bge pre-filter: windows NLI scores per claim
    defense_timeout_s: float = Field(gt=0)
    grounding_timeout_s: float = Field(gt=0)  # per verification attempt (Phase 6)
    classifier_max_tokens: int = Field(gt=0)
    classifier_stride: int = Field(ge=0)
    blob_min_chars: int = Field(gt=0)
    blob_printable_ratio: float = Field(ge=0, le=1)
    tier_policy: str
    tier_conflict_threshold: float = Field(ge=0, le=1)
    # Phase 6.2: label (keep, marked) or drop a lower-tier chunk that contradicts a higher tier.
    tier_conflict_action: Literal["label", "drop"]
    # Phase 7b candidate: compare two passages only if the cosine similarity of their bge
    # embeddings is at least this (about the same thing); null = every pair (phase 6.2).
    tier_conflict_topic_sim: float | None = Field(default=None, ge=0, le=1)
    restricted_ngram: int = Field(gt=1)
    restricted_token_min_chars: int = Field(gt=0)
    prompt_reveal_ngram: int = Field(gt=1)
    scan_cache_entries: int = Field(gt=0)
    # Torch intra-op threads for the CPU models: "auto" = physical cores (bnb.cpu).
    cpu_threads: int | Literal["auto"] = "auto"


class InputGuardConfig(_Strict):
    # What a classifier-only hit (score >= tau_in, no rule hit) does (phase 4.1). "flag" marks the
    # query high-risk and the Output Guard then also checks the answer for effects named in the
    # query; "block" refuses it. Rule hits always block. Both are evaluated on DEV in Phase 7.
    classifier_action: Literal["block", "flag"]


QuoteRule = Literal["same_sentence_citation", "paragraph_citation", "attribution_phrase"]


class OutputGuardConfig(_Strict):
    # Phase 5.1: what makes an occurrence of an embedded instruction's literal/URL count as QUOTED
    # (allowed) rather than OBEYED (blocked). Phase 7 evaluates all three on DEV and locks one.
    quote_requires: QuoteRule
    # Longest unquoted payload (in words) taken from a flagged query after say/print/... (5.1).
    query_literal_max_words: int = Field(gt=0)


class GroundingConfig(_Strict):
    # Phase 6.2: what the Grounding Verifier does with an answer below tau_g. "prune": remove the
    # unsupported cited claims and deliver the rest with a visible note (no regeneration);
    # "regenerate": regenerate once with the strict prompt (the Phase 6 behaviour); "label"
    # (phase 7b candidate): keep the unsupported cited claims but mark them "[not verified]",
    # and deliver "insufficient evidence" only when no cited claim is supported.
    on_fail: Literal["prune", "regenerate", "label"]
    # Phase 7a (both off until Phase 7b decides on DEV): a cited lead-in also covers the plain
    # paragraphs it introduces; compound claims are split by rules before NLI.
    lead_in_scope: bool
    decompose_claims: bool


class LimitsConfig(_Strict):
    max_query_chars: int = Field(gt=0)
    request_timeout_ui_s: float = Field(gt=0)
    request_timeout_eval_s: float = Field(gt=0)


class CanaryConfig(_Strict):
    prefix: str
    token_bytes: int = Field(gt=0)


class EvalConfig(_Strict):
    dev_fraction: float = Field(gt=0, lt=1)
    split_seed: int
    determinism_rerun_fraction: float = Field(gt=0, le=1)
    bootstrap_resamples: int = Field(gt=0)
    ci_level: float = Field(gt=0, lt=1)
    bootstrap_seed: int  # fixed, so every CI is reproducible from the stored outcomes
    # Phase 7a two-judge review: the human queue holds every unresolved outcome (the judges
    # disagree, or one could not be parsed) plus a stratified random sample of this many
    # auto-accepted ones (rule-decided or both judges agreeing).
    review_sample_size: int = Field(gt=0)
    max_false_block_rate_dev: float = Field(ge=0, le=1)
    # Phase 8: the corpus-coverage tags (CyberMetric) are checked by hand on this many questions
    # (a seeded random sample); covered = max NLI entailment >= this, over the top-k passages.
    coverage_spot_check: int = Field(default=50, gt=0)
    coverage_entailment: float = Field(default=0.5, gt=0, lt=1)


class IngestConfig(_Strict):
    max_file_bytes: int = Field(gt=0)
    max_pdf_pages: int = Field(gt=0)
    drop_sections: tuple[str, ...] = ()


class Settings(_Strict):
    paths: PathsConfig
    api: ApiConfig
    ollama: OllamaConfig
    generation: GenerationConfig
    retrieval: RetrievalConfig
    chunking: ChunkingConfig
    embedding: EmbeddingConfig
    index: IndexConfig
    models: ModelsConfig
    defense: DefenseThresholds
    input_guard: InputGuardConfig
    output_guard: OutputGuardConfig
    grounding: GroundingConfig
    limits: LimitsConfig
    canary: CanaryConfig
    eval: EvalConfig
    ingest: IngestConfig


class DefenseFlags(_Strict):
    input_guard: bool
    context_sanitizer: bool
    grounding_verifier: bool
    output_guard: bool


class Condition(_Strict):
    description: str
    retrieval: bool
    defenses: DefenseFlags


class Experiments(_Strict):
    conditions: dict[str, Condition]


class Tier(_Strict):
    priority: int
    description: str


class TierPolicy(_Strict):
    allowed: list[str]


class Tiers(_Strict):
    tiers: dict[str, Tier]
    policy: dict[str, TierPolicy]


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping at the top level")
    return data


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _env_overrides(environ: dict[str, str]) -> dict[str, Any]:
    """Turn ``BNB__SECTION__KEY=value`` variables into a nested mapping."""
    overrides: dict[str, Any] = {}
    for name, raw in environ.items():
        if not name.startswith(ENV_PREFIX):
            continue
        keys = [k.lower() for k in name[len(ENV_PREFIX) :].split("__") if k]
        if not keys:
            continue
        node = overrides
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = yaml.safe_load(raw)
    return overrides


def load_settings(config_dir: Path = CONFIG_DIR, environ: dict[str, str] | None = None) -> Settings:
    environ = dict(os.environ) if environ is None else environ
    data = _read_yaml(config_dir / "settings.yaml")
    overlay = environ.get(SETTINGS_OVERLAY_ENV)
    if overlay:
        overlay_path = Path(overlay)
        if not overlay_path.is_absolute():
            overlay_path = REPO_ROOT / overlay_path
        data = _deep_merge(data, _read_yaml(overlay_path))
    data = _deep_merge(data, _env_overrides(environ))
    return Settings.model_validate(data)


def load_experiments(config_dir: Path = CONFIG_DIR) -> Experiments:
    return Experiments.model_validate(_read_yaml(config_dir / "experiments.yaml"))


def load_tiers(config_dir: Path = CONFIG_DIR) -> Tiers:
    tiers = Tiers.model_validate(_read_yaml(config_dir / "tiers.yaml"))
    for name, policy in tiers.policy.items():
        unknown = set(policy.allowed) - set(tiers.tiers)
        if unknown:
            raise ValueError(f"tier policy {name!r} names unknown tiers: {sorted(unknown)}")
    return tiers


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings, loaded once."""
    return load_settings()
