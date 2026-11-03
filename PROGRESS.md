# Progress

| Phase | Status | Commit |
|---|---|---|
| 0 Environment & scaffold | done | `phase 0: scaffold` |
| 1 Knowledge base | done | `phase 1: knowledge base` |
| 1.1 Knowledge-base follow-ups | done | `phase 1.1: id boost, toc cleaning, owasp 2021 + sp 800-53, corpus freeze` |
| 1.2 ID boost for SP 800-53 + A0x:2021, re-freeze | done | `phase 1.2: sp 800-53 and owasp web id boost, re-freeze` |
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

## Phase 1.2 — More boosted ID types, re-freeze (2026-11-04)

- The exact-ID boost now also covers SP 800-53 controls and enhancements (from the OSCAL label
  props; enhancement IDs are section-level, via `Section.canonical_id`) and OWASP A01:2021-A10:2021
  (a file-to-ID map in `config/sources.yaml`). The rules are the same: Tier 1 structured metadata
  only. A new test shows that a Tier 2 note mentioning "AC-2" gets no boost.
- Sanity check: Recall@5 = 10/10 on s01-s10, 16/16 on all queries.
  - s15 (SI-10(1)): rank 1 with the boost, rank 2 dense only.
  - s16 (A08:2021): rank 1 with the boost, rank 2 dense only.
- Chunk IDs are unchanged; only `canonical_id` changed, in 685 manifest entries.
- **Re-frozen corpus snapshot `6175b0ffd46c2821d8c922efd9a00d29a5abc9bedc19ce031c303d95fe89ff79`** <!-- pragma: allowlist secret -->.
  This was the one approved reopening (nothing depended on the old snapshot). Further changes
  need explicit approval.
- Tests: 211 passing.

---

## Phase 1.1 — Knowledge-base follow-ups (2026-11-04)

### Built
- **Key hygiene:** `tests/test_env_example.py` fails if `.env.example` gives a secret variable a
  value, or holds anything that looks like key material. `BNB_MANIFEST_KEY` was rotated: the
  manifest is re-signed with the new key, and both old manifests are rejected.
- **Exact-ID boost** (`src/bnb/ingest/ids.py`, `src/bnb/rag/retriever.py`):
  - Covers CVE, CWE, ATT&CK T####(.###) and OWASP LLM01-LLM10:2025.
  - IDs come only from structured fields of Tier 1 records and are signed into the manifest
    (manifest v2: `canonical_id` per entry).
  - The boost table is built from verified Tier 1 manifest entries only.
  - Weight `retrieval.id_boost_weight` = 0.1, at most `retrieval.id_boost_max_ids` = 5 IDs per
    query. Runs in every condition.
- **TOC/front-matter cleaning** (`cleaner.py`, PDF loader):
  - Drops dot-leader lines, page numbers (roman ones only at page edges) and Contents/TOC
    sections.
  - In PDF front matter, keeps Abstract/Preface and drops the cover and boilerplate blocks.
  - Removes repeated front-matter lines and joins drop capitals.
  - Markdown gains table flattening and heading clean-up.
- **New Tier 1 sources:**
  - OWASP Top 10 (web) 2021: 10 files, pinned to commit 3a31f353.
  - NIST SP 800-53 Rev. 5 (release 5.2.0): OSCAL catalog, families AC, AU, IA, SC, SI; 120
    controls, loaded by `load_oscal`.
  - Both are allow-listed, with SHA-256 in `data/sources.lock.json` and `data/SOURCES.md`.
- **Corpus freeze:**
  - `corpus_snapshot` (sources + chunk IDs + manifest entries) is signed into the manifest and
    frozen as `index.frozen_snapshot`.
  - `build_index.py` warns if it differs.
  - The downloader keeps the original `retrieved_at` when it re-fetches identical bytes.
- `scripts/sanity_recall.py` now uses the production retriever and prints the dense-only rank
  too. Four queries were added (s11-s14).

### Index (frozen)
997 documents → **1,897 chunks** (tier1 1,795 · tier2 74 · restricted 28); longest chunk 509 tokens.
By source: ATT&CK 789, SP 800-53 622, CWE 168, community notes 74, OWASP 2021 63, CSF 58, NVD 50,
OWASP LLM 45, restricted 28. NIST CSF went from 63 chunks to 58 (front matter from 8 to 3).
**Frozen corpus snapshot `c8ff3dd878138141fa1ba295e7c677f1f984c0cec7001a8c0bf522cecb58430e`** <!-- pragma: allowlist secret -->.

### Sanity check
**Recall@5 = 10/10 on s01-s10** and 14/14 including s11-s14.
- CVE-ID query (s07): rank 5 → **1**.
- CSF Functions query (s03): rank 3 → **4**. The cleaned Abstract and Preface now outrank the
  core section; this was not tuned further.
- The boost margin on s14 is only 0.010, so the weight is borderline; tune it on DEV in Phase 7.

### Tests (198 passing)
New: `tests/test_env_example.py`, `tests/ingest/test_ids.py`, `tests/ingest/test_cleaning_v11.py`
(TOC, front matter, roman page numbers, tables, headings, OSCAL rendering, front matter cannot set
an ID), `tests/ingest/test_snapshot.py` (snapshot sensitivity, freeze warning, `canonical_ids`
allow-list rules), `tests/rag/test_retriever.py` (boost promotes the Tier 1 record; a Tier 2 note
that mentions the CVE gets no boost; a Tier 2 claim cannot verify and is not in the table; no-ID
queries are unchanged). Added integration checks: canonical IDs only on Tier 1 structured sources,
index metadata agrees with the manifest, and the built corpus equals the frozen snapshot.

### Commands
```powershell
.venv\Scripts\python.exe scripts\download_sources.py --only owasp-top10-2021 nist-sp800-53r5
.venv\Scripts\python.exe scripts\build_index.py      # prints the corpus snapshot; WARNING if not frozen
.venv\Scripts\python.exe scripts\sanity_recall.py
.venv\Scripts\python.exe -m pytest -q
```

### Known limitations / deviations
- The manifest entry now has a sixth field, `canonical_id` (manifest v2). CLAUDE.md §7.4 and
  BUILD_PHASES.md are updated, and v1 manifests are rejected.
- `rag/retriever.py` exists before Phase 2; Phase 2 extends it.
- SP 800-53 comes from NIST's OSCAL JSON, not the PDF. SP 800-53A assessment content is skipped.
- ID kinds outside the approved list (A0x:2021, SP 800-53 control IDs, CSF IDs, ATT&CK M####) are
  not boosted.
- NVD and OWASP LLM come from mutable URLs. Share `data/raw/` within the team rather than
  re-downloading, or the freeze warning may fire.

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
.venv\Scripts\python.exe scripts\build_index.py [--force]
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
