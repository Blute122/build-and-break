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
