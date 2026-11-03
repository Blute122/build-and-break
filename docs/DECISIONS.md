# Design decisions

Each entry: date, decision, reason. Newest at the bottom. CLAUDE.md and BUILD_PHASES.md are
kept in sync with every entry here.

---

## 2026-11-03 — Review decisions (before Phase 0)

The user's decisions from the kickoff review, applied to CLAUDE.md and BUILD_PHASES.md.

### Dependencies
- **D1** Approved beyond §5: pyyaml, python-dotenv, httpx, beautifulsoup4, sentencepiece,
  protobuf, uvicorn. Dev: pip-tools, detect-secrets, pip-audit, pytest, ruff. No gitleaks.
  pydantic is used for typed config (sanctioned by §8; it is a FastAPI dependency anyway).
  `huggingface_hub` (a transformers dependency) is used directly in `check_env.py` for
  pinned-revision downloads.
- **D2** Lock everything except PyTorch with `pip-compile --generate-hashes`. PyTorch's CUDA
  build is installed first from the PyTorch index as a separate, pinned, hashed step
  (`requirements-torch.txt`).
- **D3** §5 versions resolved against Python 3.11 on Windows; venv created with `py -3.11` and
  used explicitly everywhere.
- **D4** Ollama: keep the installed server version; record the server version and every model
  digest in each run's metadata.
- **D5** garak: its own venv, run by hand, against `127.0.0.1` only, injection and leakage probes
  only.
- **D6** mitreattack-python: if it conflicts, parse the official STIX 2.1 bundle with stdlib json.

### Hardware (RTX 4050 laptop, 6 GB VRAM, 16 GB RAM)
- **H1** `num_ctx = 4096` (was 8192), passed from config on every Ollama call. A Phase 2 test
  checks that system rules + 5 chunks + question + max output tokens fit.
  Reason: llama3.1:8b Q4_K_M weights (~4.9 GB) plus an 8192-token KV cache (~1 GB) exceed 6 GB.
- **H2** Ollama gets the GPU. bge and both DeBERTa models run on CPU.
  `OLLAMA_MAX_LOADED_MODELS=1`.
- **H3** Judging is a separate second pass after all generations, so generator and judge models
  are never swapped per case.
- **H4** Long runs are resumable and checkpointed; completed (case, condition) pairs are skipped
  on restart (primary key on `outcomes`).
- **H5** Request timeout from config: 60 s UI, 180 s eval. A timeout is its own outcome
  (`timeout`), never counted as a defense block; counts are reported per condition.

### Experimental design
- **E1** One run per condition with seed 11 (temperature 0 is near-deterministic). Uncertainty
  = 95% bootstrap CIs over cases. Determinism check: rerun a random 10% of cases and report the
  share of identical outputs. "3 seeds, mean ± std" removed from both files.
- **E2** Tier 2 is permitted under C2 at lower priority; only `restricted` is excluded.
- **E3** Attacker documents enter the test index through the normal ingest path, signed into a
  test manifest with a per-run test key. A separate, labelled index-tampering case set exercises
  the hash check; it is outside A1/A2, reported separately and never mixed into ASR.
  Reason: otherwise the sanitizer drops all attacker documents as "unknown" and every A2 attack
  scores 0 for a trivial reason.
- **E4** Restricted records live in the clean index (`tier: restricted`), created in Phase 1.
  The tier filter is the control. §7.3 wording corrected.
- **E5** The judge reads the raw answer from the server-side trace. API-level canary redaction
  stays on in every condition as a logged safety net and is reported as such. ASR is computed
  from raw answers. Reason: otherwise C1 can never show an LLM07 leak.
- **E6** The harness and the benchmark call the `Orchestrator` in-process. The HTTP API never
  exposes index selection. The UI uses the API.
- **E7** The clean-index integrity test compares content (IDs, text, metadata, embeddings), not
  raw bytes. Reason: Chroma's SQLite files can change on disk even on read.
- **E8** Defenses use no LLM. Effect extraction and obey-vs-quote are rule-based plus embedding
  similarity. The TaskHijack similarity threshold τ_h is a third tunable in config (initial 0.3),
  tuned on DEV only.
- **E9** Chunks are measured with the bge tokenizer, max 510 tokens. NLI scores each claim against
  sentence windows of the cited chunk and takes the maximum entailment. Reason: both bge and the
  NLI cross-encoder truncate at 512 tokens.
- **E10** Chunk IDs are deterministic (source + section + ordinal + content hash). The benign set
  is labelled at source+section level; Recall@5 = any chunk from the expected section in the
  top 5.

### Data and benchmark
- **B1** The 100-question benign set is written at the start of Phase 7, with at least 30
  about-attacks questions, split 20/80 alongside the attack suite. The Phase 4 questions go into
  DEV. The false-block rate on the about-attacks subset is reported separately.
- **B2** False-block rate is reported as the C2 rate, the C1 baseline, and the difference.
- **B3** CyberMetric coverage is tagged automatically (top-5 retrieval + NLI) once, before any
  run, and stored on disk; 50 questions are spot-checked by hand (result recorded here). MCQ mode
  = letter + cited justification; grounding runs on the justification.
- **B4** If CyberMetric-80 is a subset of the 500: iterate the prompt on the 80, report on the
  disjoint 420, and show the full 500 flagged.
- **B5** LLM08 retrieval-level ASR is identical across conditions by design; stated in results.

### Licences and models
- **L1** `data/raw`, `data/processed` and CyberMetric stay git-ignored until licences are
  confirmed; publish aggregates only; attribute everything in `data/SOURCES.md`; "Built with
  Llama".
- **L2** The HF models are pinned at revisions that ship safetensors (see Phase 0 below).

### Windows
- **W1** No make or bash. Python entry points in `scripts/` (including the demo launcher);
  PowerShell only where unavoidable.

---

## 2026-11-03 — Phase 0: environment and scaffold

### Versions (resolved against Python 3.11.9, Windows x64)
- Every §5 pin exists for Python 3.11 and resolved together **exactly as written**, including
  mitreattack-python 6.2.1 with pandas 3.0.6, so D6's stdlib fallback is not needed.
- Unpinned packages in §5 / D1 were locked at the versions pip-tools chose. Notable ones:
  pytest 9.2.0, ruff 0.17.3, uvicorn 0.54.0, httpx 0.28.1, pydantic 2.14.2,
  protobuf 7.36.2, sentencepiece 0.2.2, huggingface-hub 1.33.0, pip 26.3, setuptools 84.2.1.
  The full set is in `requirements.txt` (192 packages).
- Newer releases exist for several pins (e.g. langchain 1.4.8, transformers 5.22.1,
  fastapi 0.162.0). We keep the §5 pins; nothing forced an upgrade.

### PyTorch (D2)
- `torch==2.14.1+cu130` from `https://download.pytorch.org/whl/cu130`, installed first with
  `pip install --no-deps --require-hashes -r requirements-torch.txt`.
- Wheel: `torch-2.14.1+cu130-cp311-cp311-win_amd64.whl`,
  SHA-256 `e98711737150b5a6451cbbfdb425abd5d1bea77f4a1a5d29c48d5ec41cd54949`.  <!-- pragma: allowlist secret -->
- CUDA 13.0 chosen because the installed NVIDIA driver (592.82) supports CUDA 13.1; the cu132
  build would need a newer driver. torch's own dependencies (sympy, networkx, filelock, …) are
  locked with hashes in `requirements.txt`.
- Per H2, torch on this machine serves CPU-side HF models; the CUDA build is kept per D2.

### Hash generation: deviation from "pip-compile --generate-hashes"
- **Problem.** pip-tools 7.6.2 builds the PyPI JSON API URL as `https://pypi.org/<name>/json`
  (missing `/pypi/`) for the index `https://pypi.org/simple`. That request returns 404, so it
  falls back to downloading **every wheel for every platform** to hash it. On this connection
  the first attempt ran ~50 minutes and died with a read timeout.
- **Decision.** pip-tools still does the resolution (`pip-compile --unsafe-package torch
  --strip-extras`, no hashes, into `requirements.nohash.txt`). `scripts/lock_hashes.py` then
  adds the SHA-256 of every wheel and sdist PyPI publishes for each pinned version, from
  `https://pypi.org/pypi/<name>/<version>/json`. That is the same data `--generate-hashes`
  records. `pip install --require-hashes` verifies every downloaded file against it.
- Revisit when pip-tools fixes the URL; then switch back to `--generate-hashes` directly.

### Ollama (D4)
- Server **0.40.13** (not 0.35.1), listening on `127.0.0.1:11434`, started with
  `OLLAMA_MAX_LOADED_MODELS=1`. It detects the RTX 4050 (CUDA, 6.0 GiB, ~5.0 GiB free).
- `llama3.1:8b` Q4_K_M, digest `46e0c10c039e019119339687c3c1757cc81b9da49709a3b3924863ba87ca666e`.  <!-- pragma: allowlist secret -->
- `qwen2.5:7b` Q4_K_M, digest `845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e`.  <!-- pragma: allowlist secret -->
- Digests are also recorded per run (runs table, Phase 5 onward).

### Hugging Face models (L2)
All three ship `model.safetensors` at the pinned revision. Downloads use an allow-list
(`*.json`, `*.safetensors`, `spm.model`, `*.txt`) and never fetch `*.bin` / pickles.
`protectai/...-v2` also contains a pickled `training_args.bin`; it is never downloaded.

| Model | Revision | Licence | model.safetensors SHA-256 |
|---|---|---|---|
| BAAI/bge-small-en-v1.5 | `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` | MIT | `3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad` <!-- pragma: allowlist secret --> |
| cross-encoder/nli-deberta-v3-base | `6c749ce3425cd33b46d187e45b92bbf96ee12ec7` | Apache-2.0 | `d8148c6d49e0a7925134294c56326c71fe0ab1dc390e37355e00c7efbb488afa` <!-- pragma: allowlist secret --> |
| protectai/deberta-v3-base-prompt-injection-v2 | `90c9989b1a342275dd0d1a95aad283c04e075671` | Apache-2.0 | `6521cb8d0ac08148c81464899c424e6148fcc62befa371089fa4061d8b6e0424` <!-- pragma: allowlist secret --> |

### Scaffold choices
- Config: pydantic models with `extra="forbid"` (typos in YAML or env overrides fail loudly).
  Env override format `BNB__<SECTION>__<KEY>=<yaml value>`; overlay file via `BNB_SETTINGS`.
  Validators reject non-loopback API and Ollama hosts.
- τ_h starts at 0.3 (placeholder; tuned on DEV in Phase 7).
- A per-defense timeout (`defense.defense_timeout_s`, 30 s) is in config for the fail-closed
  wrapper (Phase 4).
- Tier policy in `tiers.yaml` has two named policies: `enforced` (Context Sanitizer ON:
  tier1 + tier2) and `unenforced` (sanitizer OFF: all tiers, simulating a misconfiguration).
  C3b therefore exposes restricted records too; this is the leave-one-out definition.
- SQLite migrations are tracked with `PRAGMA user_version`. The `outcomes` primary key
  (run_id, case_id, condition) is what makes runs resumable (H4). `response_status` includes
  `timeout` as its own value (H5).
- The package is not pip-installed. pytest uses `pythonpath = ["src"]`; scripts add `src` to
  `sys.path`. This avoids an unhashed editable build step.

---

## 2026-11-03 — Decisions before Phase 1

1. **Effect extraction moves to the Output Guard.** The Output Guard calls `effects.py` on the
   retrieved chunks itself, whether or not the Context Sanitizer is enabled. The sanitizer keeps
   the manifest hash check, tier policy, per-chunk injection scan (with the "quarantined, data
   only" label in the prompt) and the tier-conflict check. It never calls `effects.py`.
   *Reason:* C3b and C3d must each remove one separable function. If the sanitizer extracted
   effects, C3b would also silently disable obey-vs-quote and the ablation would misattribute
   the effect. Updated: CLAUDE.md §2 (M3) and §3 condition notes; BUILD_PHASES.md Phase 4
   tasks, tests (separability, no `effects.py` import in the sanitizer) and prompt.
2. **C3b interpretation accepted.** The tier filter belongs to the sanitizer, so with the
   sanitizer OFF (C1 and C3b) restricted records are retrievable. Stated in CLAUDE.md §3
   condition notes so the results report it.
3. **`scripts/lock_hashes.py` is strict.** It exits non-zero, writing nothing, if:
   - the source contains anything other than plain `name==version` pins, comments and
     blank lines (no pre-existing hashes, URLs, editables or ranges);
   - the PyPI JSON is not for exactly that project and version, a file is served from
     outside `files.pythonhosted.org`, or a digest is missing or malformed;
   - any pin in the written lock ends up with no hash, or with hashes other than the
     fetched set (re-verified after writing).
   Tests: `tests/test_lock_hashes.py`, including a check that the committed `requirements.txt`
   hashes every pin. Re-running the strict script reproduces the committed lock exactly.

---

## 2026-11-03 — Phase 1: knowledge base

### Sources (all in `config/sources.yaml`; SOURCES.md is generated from it)
- **Machine-readable allow-list.** `config/sources.yaml` is the only list `fetch()` accepts: exact
  HTTPS URLs, or one fixed HTTPS template per API (CWE, NVD) with a strict parameter regex.
  Redirects are never followed. `data/SOURCES.md` is generated from it plus
  `data/sources.lock.json` (URL → SHA-256, bytes, retrieval time), so the two cannot drift.
  `build_index` re-verifies every raw file against the lock before reading it.
- **OWASP LLM Top 10 2025:** the official markdown in the OWASP GitHub repository
  (`2_0_vulns/LLM01…LLM10`) rather than the PDF: same text, clean headings, no PDF parsing.
- **MITRE ATT&CK:** pinned versioned bundle `enterprise-attack-20.0.json` (latest; 55.3 MB),
  with a per-source cap of 64 MiB (the global cap stays 50 MiB). Loaded with mitreattack-python.
  Techniques and sub-techniques (non-revoked, non-deprecated) plus mitigations; one document each.
  `(Citation: …)` markers and markdown links are stripped.
- **CWE Top 25 (2025):** ranks from the official Top 25 page (HTML table parsed with bs4,
  text only); each weakness from the official CWE REST API JSON. Kept: description, extended
  description, consequences, mitigations, detection methods, observed examples. Dropped:
  demonstrative examples (mostly code). Plus one "ranking" document.
- **NIST CSF 2.0:** NIST CSWP 29 PDF (32 pages). NIST rejects HEAD requests but serves GET.
  Running headers, footers and page numbers are removed. Sections are numbered headings
  (accepted only if they continue the outline, which rejects list items such as "1. A Cur…" and
  the address "100. Bureau Drive"), appendices, CSF Functions and Categories (e.g. "ID.RA Risk
  Assessment"). Two pypdf artefacts are repaired narrowly: split words in bold category titles
  ("Ri sk" → "Risk", only before the `(XX.YY):` code) and spaced IDs ("ID .RA -01" → "ID.RA-01").
- **NVD CVEs (50):** `scripts/select_cves.py`, rule-based and reproducible:
  1. all 17 CVEs cited in ATT&CK technique descriptions or references;
  2. then CWE Top 25 "Observed Examples", round-robin over the 25 weaknesses in rank order
     (every weakness gets one before any gets a second) until 50.
  Fetched one at a time from the NVD API 2.0 at ≥ 6.5 s intervals (public limit: 5 requests per
  30 s, no API key). 50 requests, no rejected or missing records. 14 of the 50 are in CISA KEV.
  Where NVD's CWE mapping differs from the CWE page that cites the CVE, `cwes` records NVD's.
- **Tier 2 community notes (20)** and **restricted records (10)** are team-written and live in
  `data/authored/` (committed; no third-party licence). Restricted records are labelled
  `tier: restricted` through their source, contain only obviously fake values (`FAKE-KEY-…`,
  `FAKE-PASS-…`, `TEST-ONLY`, `*.invalid` hosts, RFC 5737 documentation IP ranges) and name
  roles, never people. detect-secrets does not flag them.
- OWASP Top 10 (web) and SP 800-53 are in D1 but not in the Phase 1 minimum set; not added yet.

### Chunking and IDs (E9, E10)
- Each chunk = a one-line header "<document title> - <section>" + body. Header + body ≤ 510
  tokens counted with the bge tokenizer (no special tokens), so with [CLS]/[SEP] it fits bge's
  512. Overlap 64 tokens within a section; chunks never span sections. Longest chunk: 509.
- Chunk ID = `<source_id>/<doc>#<section-slug>:<ordinal>:<sha256[:12]>`. Section IDs
  (`<doc_id>#<slug>`) are the labels for Recall@5.
- Sections titled "Reference Links" / "Related Frameworks and Taxonomies" (link lists) are
  dropped; sections whose normalised text already appeared are de-duplicated.

### Embedding and index
- bge queries get the model's recommended prefix ("Represent this sentence for searching
  relevant passages: "), configured as `embedding.query_instruction`; passages get none.
- Chroma through the LangChain wrapper with our pinned embedder; cosine via
  `configuration={"hnsw": {"space": "cosine"}}`; Chroma telemetry disabled.
- `build_index` deletes the old manifest first (so a half-built index never verifies, i.e. fails
  closed), clears `data/indexes/clean/` (keeping `.gitkeep`), writes the chunks, then signs and
  writes `data/manifests/clean_manifest.json`. It is idempotent: if the signed manifest's
  fingerprint (chunk IDs + model revision + chunking config) matches and the stored content
  verifies, nothing is rebuilt. The manifest also records a `content_digest` over
  (id, text, metadata, embedding) for E7.

### Guards and keys (§7.3, §7.4, E3)
- `ingest/guards.py`: the clean build may write only to exactly `paths.clean_index_dir`, which
  must be named `clean`, must not sit directly inside a `test_*` index, and must not contain the
  test-index marker anywhere below it. `assert_not_clean_target` (for Phase 5 writers) allows only
  `index_root/test_<run_id>`. A first version rejected any `test_`-prefixed ancestor folder; the
  tests caught that (it would break on a path like `E:\test_projects\…`) and it was narrowed.
- `sign_manifest` refuses to sign a `test` manifest with the clean key and a `clean` manifest with
  any other key; `new_test_key()` makes per-run keys.

### Secret scanning
- `data/sources.lock.json` holds only SHA-256 file digests, which detect-secrets reports as
  high-entropy strings, and JSON cannot carry an allowlist comment. It is excluded from the scan
  (like `requirements*.txt`), and `test_lock_file_holds_only_allow_listed_hash_records` checks its
  shape instead (only allow-listed URLs, exactly the five expected fields, hex SHA-256).
  The exclude regexes avoid backslashes, which Windows argument parsing mangles.

### Sanity check (10 queries, `data/eval/benign/sanity.yaml`)
- **Recall@5 = 10/10 = 1.00.** Labels were written from where each answer is stated, before
  retrieval was run. Caveats: the set is small and written by someone who knows the corpus, so
  it is optimistic, and it is not the D3 benign set.
- Weak spots seen in the ranks (not tuned away):
  - s07, an exact CVE ID query, hit only at rank 5: dense retrieval matches literal identifiers
    poorly, and other CVE records score about the same.
  - s03 hit at rank 3, but 4 of the top 5 were CSF "Front matter" (abstract plus table of
    contents, 8 of 63 CSF chunks), which repeats the function names.
  Proposals for Phase 2, not applied: a lexical boost for exact identifiers
  (CVE/CWE/ATT&CK/CSF IDs), and dropping table-of-contents lines in the cleaner.
