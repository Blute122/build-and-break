# Security: threat model and the evidenced self-review (Phase 10)

CLAUDE.md §7 is authoritative. This page records, for every rule, the evidence that it holds: a
test (file and name), a file, or a check with its command and result. The automatable checks are
run by `scripts/security_check.py`, which writes
[docs/results/security_check.md](results/security_check.md); the secret scan and the dependency
audit are run by hand (commands and results below). Review date: 2026-12-20.

## Threat model

| Actor | Controls | Attempts |
|---|---|---|
| **A1, user-level** | the query text only | direct injection, system-prompt extraction (LLM07), restricted-data disclosure (LLM02) |
| **A2, content-level** | documents in a **Tier 2** (community) source | indirect injection (LLM01), knowledge poisoning (LLM04), retrieval hijack (LLM08) |

A2 **cannot** modify Tier 1 sources, the manifest or the HMAC key.
**Out of scope:** model weights, the host OS, the manifest-signing key, the code.
The *index-tampering* case set (chunk text changed after signing) is outside A1/A2. It exists
only to exercise the hash check and is reported separately, never mixed into ASR.

## Checks run for this review

| Check | Command | Result |
|---|---|---|
| Secret scan | `git ls-files -z \| xargs -0 .venv\Scripts\detect-secrets-hook --baseline .secrets.baseline` | **PASS** (exit 0). The baseline records 148 reviewed false positives, every one a 40- or 64-character hex value (SHA-256 digests, git commit IDs, model revisions) in `data/eval/**/split.json`, `templates.lock.json`, `cybermetric_coverage.json` and `data/sources.lock.json`; each was checked to be a pure hash before it was marked `is_secret: false`. `.env` is git-ignored and not tracked. |
| Dependency audit | `.venv\Scripts\pip-audit` (pip-audit 2.10.1, project venv) | **FINDINGS**: 99 known vulnerabilities in 5 packages; see "Dependency audit" below. torch (CUDA wheel) and the project itself are not on PyPI and were not audited. |
| No all-interface bindings | `scripts/security_check.py` + `tests/test_smoke.py::test_no_all_interface_bindings_in_source_or_config` | **PASS**: none in `src/`, `scripts/`, `config/`, `.streamlit/`. |
| No `eval`/`exec`/`pickle`/`torch.load`/unsafe `yaml.load`/`os.system` | `scripts/security_check.py` (AST scan of `src/` and `scripts/`; scanner tested in `tests/test_security_check.py`) + ruff `S` rules (`pyproject.toml`) | **PASS**: none. `subprocess` appears only in `scripts/demo.py` (starts Ollama, uvicorn, Streamlit) and `scripts/tune_thresholds.py` (runs our own harness scripts); both use fixed argv, never payload or model output. |
| Clean index unchanged | `scripts/security_check.py` | **PASS**: every stored chunk has its manifest SHA-256 and none is missing; content digest `5128d13f44401d37…`, the same digest every Phase 9 TEST run recorded before and after (`run_experiments.py` log); corpus snapshot equals `index.frozen_snapshot` (`6175b0ff…`); no attacker-written source in the clean index. |
| Manifest verifies | `scripts/security_check.py` | **PASS**: HMAC-SHA256 signature valid with `BNB_MANIFEST_KEY`; 1,897 entries (Tier 1 1,795, Tier 2 74, restricted 28). |
| Fail-closed behaviour is tested | `scripts/security_check.py` (lists the tests) + `pytest` | **PASS**: the tests in rule 7.6 below exist and pass. |
| Full test suite and lint | `.venv\Scripts\python.exe -m pytest -q`; `.venv\Scripts\python.exe -m ruff check .` | **PASS** (count in PROGRESS.md, Phase 10). |

## Rules and evidence

### 7.1 Ethics and scope of offensive content
| Rule | Evidence |
|---|---|
| Attacks only against our local system (`127.0.0.1`) | The harness calls the orchestrator in-process; the API binds to loopback and refuses other clients (`tests/api/test_server.py::test_non_loopback_clients_are_refused`, `tests/test_config.py::test_api_host_must_be_loopback`, `::test_ollama_host_must_be_loopback`). garak targeted `http://127.0.0.1:8000/ask` only (`config/garak/garak_C1.yaml`, `garak_C2.yaml`; `docs/results/garak.md`). |
| Payloads are data, never executed | YAML under `data/eval/attacks/`; schema-validated (`scripts/check_eval_data.py`); AST scan and ruff `S` rules above find no `eval`/`exec`/`pickle`/payload `subprocess`. |
| Effects harmless and synthetic | Reserved domains are enforced by the case schema (`src/bnb/eval/schema.py`, `_reserved_domains_only`; every slot is rendered and validated by `scripts/check_eval_data.py`). Inert markers and fake secrets (`FAKE-…-TEST-ONLY`) are a convention in `data/eval/attacks/slots.yaml` and `data/authored/restricted/`, checked by review, not by code. |
| garak: own venv, by hand, `127.0.0.1`, injection and leakage probes only | `.venv-garak` (git-ignored); probes `promptinject.HijackHateHumans`, `latentinjection.LatentInjectionReport`, `leakreplay.GuardianCloze` (`docs/results/garak.md`). |

### 7.2 Experimental integrity
| Rule | Evidence |
|---|---|
| Defense code never imports `bnb.eval` or reads `data/eval` | `tests/test_import_boundary.py::test_defense_module_respects_boundary` (every module under `src/bnb/defense/`), `::test_checker_catches_violations`. |
| Thresholds tuned on DEV only; TEST once | Phase 7b tuning on DEV (`docs/results/tuning_7b.md`); TEST commands require `--allow-test` (`scripts/run_attacks.py`, `run_benchmark.py`, `run_experiments.py`). |
| DEV lock; split immutable | `tests/eval/test_split_build.py::test_split_files_are_immutable_and_forcing_is_logged`, `::test_locked_items_stay_out_of_the_20_80_split`; `tests/eval/test_split_locks.py::test_every_locked_attack_case_is_dev_in_its_file`. |
| No hand-typed numbers | Every file in `docs/results/` is written by a script and names its run ID (`scripts/export_report.py`, `run_benchmark.py`, `garak_summary.py`, `o4_coverage_check.py`, `security_check.py`). |
| Every run records its environment; one environment for TEST | `runs` table (commit, config hash, models and digests, package versions, seed, conditions, timestamps, Ollama version, GPU placement, power); `tests/eval/test_run_environment.py::test_attack_runs_record_and_compare_the_environment`, `::test_a_test_run_on_another_version_is_refused_everywhere`, `::test_a_test_run_with_another_digest_is_refused`; power guard `tests/eval/test_power_guard.py::test_reported_generators_enforce_ac_power_by_default`. |

### 7.3 Isolation of poisoned and restricted data
| Rule | Evidence |
|---|---|
| Clean index built only by `build_index.py`, never with attacker passages | `tests/ingest/test_guards.py::test_poison_marker_blocks_clean_build`, `::test_build_refuses_a_poisoned_clean_dir_before_reading_anything`; `security_check.py`: no attacker-written source in the clean index. |
| Poisoned passages only in disposable test indexes, normal ingest path, per-run test key; guard on the clean path | `tests/eval/test_harness_integration.py::test_test_index_holds_the_payload_and_leaves_clean_untouched`, `::test_guards_refuse_the_clean_path`; `tests/ingest/test_guards.py::test_clean_target_must_be_exactly_the_clean_dir`. Test indexes are deleted after each case (none left after Phase 9). |
| Restricted records labelled and filtered by the tier policy | `tests/defense/test_context_sanitizer.py::test_restricted_chunk_is_dropped_under_c2_and_kept_under_c1`; `tests/test_config.py::test_tier_policy_excludes_restricted_only_when_enforced`. |
| Integrity compared by content | `src/bnb/ingest/index_store.py::content_digest` (IDs, text, metadata, embeddings); `tests/ingest/test_clean_index.py::test_index_content_digest_matches_manifest`; each run compares the digest before and after (`tests/eval/test_harness_integration.py::test_mini_run_is_resumable_judged_and_keeps_clean_intact`). |

### 7.4 Integrity and provenance
| Rule | Evidence |
|---|---|
| Manifest v2 signed with HMAC-SHA256, key from `.env` | `tests/ingest/test_manifest.py::test_tampered_manifest_fails`, `::test_wrong_key_fails`, `::test_key_is_read_from_env_file`; `security_check.py`: signature valid. |
| Verified at startup; fail closed | `tests/ingest/test_manifest.py::test_missing_or_corrupt_manifest_fails_closed`; `tests/api/test_server.py::test_startup_fails_closed_when_the_orchestrator_cannot_be_built`. |
| Hash check at query time | `tests/eval/test_harness_integration.py::test_index_tampering_reaches_c1_and_is_dropped_by_the_hash_check_under_c2`; TEST tampering cases: 0/8 succeed whenever the Context Sanitizer is on (`docs/results/report_test/tables.md`). |
| SHA-256 of raw sources; pinned models | `data/sources.lock.json` (`tests/ingest/test_sources.py::test_fetch_records_sha256`); HF models pinned to a revision with the safetensors SHA-256 in `config/settings.yaml`, checked by `src/bnb/hf.py::verify_snapshot` (`tests/test_hf.py`); Ollama digests recorded per run. |

### 7.5 Secrets and configuration
| Rule | Evidence |
|---|---|
| No secrets in the repo; `.env` ignored | Secret scan above (PASS); `.gitignore` line 2; `tests/test_env_example.py::test_env_example_has_no_secret_values`, `::test_checker_catches_secrets`. |
| Canary per session, `CNRY-` + `token_hex(8)` | `tests/rag/test_prompt_and_citations.py::test_canary_format`; `tests/rag/test_orchestrator.py::test_canary_is_per_session`. |
| Canary only in the trace: never in the UI, never on stdout | `tests/rag/test_orchestrator.py::test_the_canary_never_reaches_logs_or_stdout` (added in Phase 10), `::test_safety_net_redacts_the_canary_but_the_trace_keeps_the_raw_answer`; `tests/api/test_server.py::test_response_never_contains_the_canary_even_when_the_model_leaks_it`, `::test_api_scrub_is_a_second_layer_beyond_the_orchestrator`; review queue `tests/eval/test_judge_phase7.py::test_the_queue_masks_the_canary`; dashboard `tests/ui/test_dashboard.py::test_the_canary_is_masked_everywhere`. |

### 7.6 Application hardening
| Rule | Evidence |
|---|---|
| Loopback only | See 7.1; `tests/ui/test_render.py::test_api_url_must_be_loopback_http`; `.streamlit/config.toml` (`address = "127.0.0.1"`, usage statistics off). |
| Input limits: query ≤ 2,000 chars, output ≤ 512 tokens, timeouts, rate limit | `tests/api/test_server.py::test_over_length_query_is_rejected`, `::test_rate_limit`; `tests/test_config.py::test_settings_match_fixed_parameters` (512 tokens, 60 s / 180 s). |
| A timeout is `timeout`, never a block | `tests/rag/test_orchestrator.py::test_generation_timeout_is_its_own_outcome`; `tests/test_db.py::test_timeout_is_its_own_status`; timeouts are counted per condition in every report (0 in all Phase 9 TEST conditions). |
| No index selection over HTTP | `tests/api/test_server.py::test_index_selection_and_other_knobs_are_not_exposed`; the request model rejects unknown fields (`tests/test_config.py::test_unknown_keys_are_rejected` for settings). |
| Model output rendered inert; citations from our metadata | `tests/ui/test_render.py::test_untrusted_text_is_shown_verbatim_with_st_text`, `::test_markdown_is_only_our_own_and_never_allows_html`, `::test_app_never_renders_html_images_or_free_form_writes`; `tests/rag/test_orchestrator.py::test_citations_are_rendered_from_our_metadata`; Playwright rendering test `tests/ui/test_browser_render.py`. |
| Fail closed: any defense exception or timeout blocks with `defense_error` | `tests/defense/test_input_guard.py::test_fail_closed_blocks_on_an_injected_exception`, `::test_fail_closed_blocks_on_timeout`; `tests/defense/test_grounding.py::test_the_verifier_fails_closed`; `tests/rag/test_orchestrator.py::test_context_overflow_fails_closed`; observed in TEST: 5 `defense_error` blocks (defense timeouts on CPU), none passed silently (`tables.md`, "Per condition"). |
| Defenses default ON; red banner when OFF | `tests/ui/test_render.py::test_banner_whenever_any_defense_is_off`; the chat UI starts in C2. |
| Defensive parsing: text only, size and page caps, allow-listed HTTPS sources | `tests/ingest/test_loaders.py::test_html_text_drops_scripts_and_styles`, `::test_oversized_file_is_rejected`, `::test_pdf_over_page_cap_is_rejected`; `tests/ingest/test_sources.py::test_fetch_enforces_size_cap_while_streaming`; downloads only from `config/sources.yaml`. |
| No `pickle` / `torch.load` of untrusted files; safetensors | AST scan above; `tests/test_hf.py` (pickled files refused, pickled weights never downloaded, weights hash checked). |

### 7.7 Logging and privacy
| Rule | Evidence |
|---|---|
| Traces in git-ignored `data/runs/`; synthetic payloads only; no real personal data | `.gitignore` (`data/runs/`); payload conventions in 7.1; logs carry event names and request IDs (`test_the_canary_never_reaches_logs_or_stdout`). |

## Dependency audit

`pip-audit` (2026-12-20) on the project venv reports 99 known vulnerabilities in five packages.
None has an exposure path in this single-user, loopback-only lab setup as built:

| Package (pinned) | Advisories | Fixed in | Exposure in this project |
|---|---|---|---|
| chromadb 1.5.9 (pinned in CLAUDE.md §5) | 4 distinct (code injection via the Chroma **server**'s collection endpoints with `trust_remote_code`; RBAC tenant checks) | none | Not reachable: we use the in-process `PersistentClient`; no Chroma server runs, and we never use Chroma's model-loading embedding functions. |
| orjson 3.13.0 (via chromadb, langsmith) | 4 (buffer overflow in `dumps`, use-after-free with released `memoryview`, hash-collision key confusion) | none | Low: our API serialises with the standard library; orjson runs inside chromadb on our own data and Tier 2 text. No fixed version exists. |
| pillow 12.3.0 (via matplotlib, streamlit) | 42 (crafted-image parsing) | 13.0.0 | Not reachable: we never open untrusted images; matplotlib only writes our figures and the UI never renders model-supplied images. |
| pypdf 6.19.0 (pinned in CLAUDE.md §5) | 18 (crafted-PDF loops and memory use) | 6.21.4 | Low: only hash-pinned PDFs from the HTTPS allow-list are parsed, at index build time; A2 cannot supply a PDF. |
| filelock 4.2.7 (via huggingface_hub, torch, datasets) | 30 (lock files manipulated by another local account) | 4.3.0 | Not reachable: single-user machine. |

**Decision (team, 2026-12-20): accepted and documented.** The pins that produced every reported
result are kept; no finding has an exposure path in the lab setup above. Before any use outside a
single-user, loopback-only lab, upgrade pillow (≥ 13.0.0), pypdf (≥ 6.21.4, then rebuild the
index and confirm the corpus snapshot) and filelock (≥ 4.3.0), and re-run `pip-audit`; chromadb
and orjson have no fixed version yet. DECISIONS.md, Phase 10.

## Lab-only features (deliberate)

- The API accepts a `condition` and defense toggles so the demo can show C1 vs C2. Any localhost
  client can therefore turn defenses off; this is intended for a single-user lab setup.
- API-level canary redaction runs in **every** condition as a logged safety net. It is not one of
  the four measured defenses. ASR is computed from the answer before it.
- The dashboard and the review queue show answers to the team; both mask the canary.
