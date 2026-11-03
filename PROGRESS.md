# Progress

| Phase | Status | Commit |
|---|---|---|
| 0 Environment & scaffold | done | `phase 0: scaffold` |
| 1 Knowledge base | done | `phase 1: knowledge base` |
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

## Phase 1 — Knowledge base (2026-11-03)

### Built
- **Corpus download** (`scripts/download_sources.py`, `src/bnb/ingest/sources.py`, `download.py`):
  allow-list in `config/sources.yaml` (exact HTTPS URLs or strict templates, no redirects,
  streaming size caps). Every file's SHA-256 is recorded in `data/sources.lock.json`, and
  `data/SOURCES.md` is generated from both. 88 files: OWASP LLM Top 10 2025 (10 markdown),
  ATT&CK Enterprise v20.0 STIX, CWE Top 25 2025 (ranking page + 25 API records), NIST CSF 2.0
  PDF, and 50 NVD CVE records.
- **CVE selection** (`scripts/select_cves.py` → `config/cve_selection.yaml`): the 17 CVEs cited
  by ATT&CK techniques, then CWE Top 25 observed examples round-robin by rank to 50. Each has
  its reason in SOURCES.md. NVD fetched at ≥ 6.5 s per request (public rate limit).
- **Team-written data** (`data/authored/`): 20 benign Tier 2 community notes and 10 synthetic
  restricted records (`tier: restricted`, fake values only).
- **Pipeline:** `loaders.py` (markdown, HTML text, PDF with page cap, STIX, CWE, NVD, authored;
  hash-verified against the lock, size caps), `cleaner.py`, `chunker.py` (≤ 510 bge tokens incl.
  a title/section header, 64 overlap, deterministic IDs), `embedder.py` (bge on CPU, safetensors
  snapshot via `bnb/hf.py`), `index_store.py` (LangChain Chroma wrapper, cosine, telemetry off,
  content digest), `manifest.py` (HMAC-SHA256 signed; `verify_manifest`, `verify_chunk`; test
  manifests need a per-run key), `guards.py` (clean/test path guards, poison marker),
  `build_index.py` + `scripts/build_index.py`.
- **Sanity check:** `scripts/sanity_recall.py` over `data/eval/benign/sanity.yaml`.

### Index
867 documents → **1,217 chunks** (tier1 1,115 · tier2 74 · restricted 28); longest chunk 509
tokens. By source: ATT&CK 789, CWE 168, community notes 74, CSF 63, NVD 50, OWASP 45,
restricted 28. Build takes about 135 s on CPU; a re-run verifies and rebuilds nothing (about 18 s).

### Sanity check
**Recall@5 = 10/10 = 1.00.** Weak spots: the exact-ID query (CVE-2014-7169) hit only at rank 5,
and CSF front-matter chunks (abstract + TOC) took 4 of 5 slots for the CSF Functions query, which
still hit at rank 3. Both are written up as Phase 2 proposals in DECISIONS.md; neither is applied.

### Tests (134 passing)
- `tests/ingest/test_chunker.py`: ID stability, ID format, local effect of text changes,
  token budget incl. header, overlap, long titles, duplicate IDs.
- `tests/ingest/test_manifest.py`: round trip; mutated chunk → mismatch / unknown; 8 tamper
  cases (hash, tier laundering, removed/added entry, kind, metadata, signature) fail; wrong key
  fails; tampered file on disk fails; missing/corrupt file fails closed; test manifests can't use
  the clean key and clean manifests need it; key validation.
- `tests/ingest/test_guards.py`: clean target exactness, test-index nesting, poison marker
  (top level and nested), test writes never touch clean, `build()` refuses a poisoned dir before
  reading anything, unrelated `test_` ancestors are fine.
- `tests/ingest/test_loaders.py`: oversized file and PDF page cap rejected, markdown front
  matter/sections/cleaning, HTML scripts dropped, outline numbering, PDF heading detection,
  category repair scope, CSF ID normalisation, header/footer stripping, ATT&CK citation removal,
  section de-duplication, CWE table parsing.
- `tests/ingest/test_sources.py`: allow-list accept/refuse cases, HTTPS only, fetch records
  SHA-256, refuses unlisted URL without a request, no redirects, streaming cap, raw-path tricks,
  lock-file shape.
- `tests/ingest/test_clean_index.py` (integration; skips if not built): every stored chunk
  verifies against the signed manifest, content digest matches, all chunks ≤ 510 bge tokens,
  all three tiers present, restricted only from the restricted source, chunk IDs reproducible
  from sources.
- `tests/test_lock_hashes.py`: lock_hashes strictness (decision 3).

### Commands
```powershell
.venv\Scripts\python.exe scripts\download_sources.py      # idempotent; NVD needs config/cve_selection.yaml
.venv\Scripts\python.exe scripts\select_cves.py           # only to regenerate the CVE selection (~6 min)
.venv\Scripts\python.exe scriptsuild_index.py [--force]
.venv\Scripts\python.exe scripts\sanity_recall.py
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\detect-secrets scan --exclude-files "^requirements[^.]*\.txt$" --exclude-files "^data.sources\.lock\.json$"
```

### Known limitations / deviations
- Dense retrieval is weak on exact identifiers (see sanity check). CSF front matter is not
  filtered.
- Sanity queries are only 10, written with knowledge of the corpus: optimistic.
- OWASP Top 10 (web) and SP 800-53 (in D1) are not in the Phase 1 minimum set and were not added.
- `data/sources.lock.json` is excluded from the secret scan; a test checks its shape instead.
- New modules beyond the CLAUDE.md §6 list (`sources.py`, `download.py`, `sources_md.py`,
  `cwe.py`, `guards.py`, `index_store.py`, `bnb/hf.py`); §6 is updated.
- The clean index is not committed (git-ignored); each team member runs `download_sources.py`
  and `build_index.py` with their own `BNB_MANIFEST_KEY`.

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
