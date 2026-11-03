# Progress

| Phase | Status | Commit |
|---|---|---|
| 0 Environment & scaffold | done | `phase 0: scaffold` |
| 1 Knowledge base | not started | |
| 2 RAG engine + API | not started | |
| 3 Chat UI | not started | |
| 4 Core defenses | not started | |
| 5 Mini attack harness (FIRST DEMO) | not started | |
| 6 Grounding Verifier | not started | |
| 7 Full attack suite + split | not started | |
| 8 Benchmark | not started | |
| 9 Experiments & dashboard | not started | |
| 10 Hardening, docs & demo | not started | |

---

## Phase 0 — Environment & scaffold (2026-11-03)

### Built
- Repo layout from CLAUDE.md §6: `src/bnb/{ingest,rag,defense,eval,store,api,ui}` with
  placeholder modules naming the phase that implements each.
- `config/settings.yaml` (all fixed parameters, pinned HF revisions + SHA-256),
  `settings.dev.yaml` (overlay: `llama3.2:3b`), `experiments.yaml` (C0–C3d),
  `tiers.yaml` (tier1, tier2, restricted + `enforced` / `unenforced` policies).
- `src/bnb/config.py`: typed pydantic loader. Unknown keys are rejected,
  `BNB__SECTION__KEY` env overrides, `BNB_SETTINGS` overlay, loopback-only validators for the
  API and Ollama hosts.
- `src/bnb/store/db.py`: SQLite schema (`runs`, `cases`, `outcomes`, `benchmark_results`) with
  `PRAGMA user_version` migrations; resumable `(run_id, case_id, condition)` key; `timeout` as
  its own status.
- `scripts/check_env.py`: pass/warn/fail table covering Python, torch/GPU, Ollama version, models
  and digests, `.env`, and the HF downloads at pinned revisions (safetensors only, SHA-256
  verified, no pickles).
- `scripts/lock_hashes.py`: adds PyPI hashes to the pip-compile lock (pip-tools workaround; see
  DECISIONS.md).
- `requirements.in`, `requirements.nohash.txt` (pip-compile output), `requirements.txt`
  (192 packages, hashed), `requirements-torch.txt` (torch 2.14.1+cu130, hashed).
- `.env.example`, `.gitignore`, `.gitattributes` (LF), `.secrets.baseline` (detect-secrets),
  `pyproject.toml` (ruff incl. bandit `S` rules, pytest).
- Docs: `docs/SECURITY.md` (condensed threat model + rules), `docs/DECISIONS.md` (review
  decisions D/H/E/B/L/W + Phase 0 facts), `data/SOURCES.md` (stub + model table), `README.md`
  (setup stub).
- The review decisions were applied to `CLAUDE.md` and `BUILD_PHASES.md`.

### Tests (42 passing)
- `test_import_boundary.py`: AST check that `src/bnb/defense/**` never imports `bnb.eval`
  (absolute, relative, `__import__`, `importlib`) and never references `data/eval` or test
  markers. Includes self-tests proving the checker catches each form.
- `test_config.py`: fixed parameters, env overrides, dev overlay, loopback validation,
  unknown-key rejection, C0–C3d shape (each C3x has exactly one defense OFF), tier policy.
- `test_db.py`: schema creation, idempotent `init_db`, resume key, `timeout` status, refusal of
  a newer schema.
- `test_smoke.py`: every module imports, settings load, no all-interface binds in src/config.

### Commands
```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --no-deps --require-hashes -r requirements-torch.txt
.venv\Scripts\python.exe -m pip install --require-hashes -r requirements.txt
$env:OLLAMA_HOST = "127.0.0.1:11434"; $env:OLLAMA_MAX_LOADED_MODELS = "1"; ollama serve
ollama pull llama3.1:8b; ollama pull qwen2.5:7b
.venv\Scripts\python.exe scripts\check_env.py
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\detect-secrets scan --exclude-files "(^|/)requirements[^/]*\.txt$" --baseline .secrets.baseline
```
Re-locking after changing `requirements.in`:
```powershell
.venv\Scripts\pip-compile --unsafe-package torch --strip-extras --output-file requirements.nohash.txt requirements.in
.venv\Scripts\python.exe scripts\lock_hashes.py requirements.nohash.txt requirements.txt
```

### Acceptance results
- Fresh Python 3.11 venv: `requirements-torch.txt` then `requirements.txt`, both with
  `--require-hashes`, installed successfully; key imports work; CUDA available.
- `check_env.py`: 10/10 without failure. One WARN: `.env` missing (needed from Phase 1).
- `pytest -q`: 42 passed. `ruff check .`: clean. `detect-secrets`: 0 findings.

### Known limitations / deviations
- **Hashes are not produced by `pip-compile --generate-hashes`.** pip-tools 7.6.2 requests
  the wrong PyPI JSON URL and falls back to downloading every platform's wheels. Hashes come
  from PyPI's per-version JSON instead; pip still verifies every file (DECISIONS.md).
- Ollama server is 0.40.13, not 0.35.1 (D4). It was started by hand with `ollama serve`; the
  Ollama tray app is not configured with `OLLAMA_MAX_LOADED_MODELS=1`, so start it as shown.
- `requirements.txt` hashes cover all platforms, but only Windows/Python 3.11 was tested.
- Without Windows Developer Mode, the HF cache stores copies instead of symlinks (more disk).
- `.env` / `BNB_MANIFEST_KEY` not created yet: each team member generates their own before
  Phase 1.
- garak's venv is not set up yet (Phase 9, D5).
