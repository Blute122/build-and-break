# Security — threat model and rules (condensed from CLAUDE.md §2 and §7)

CLAUDE.md is authoritative. This page is the short version, and in Phase 10 it becomes the
evidenced checklist (one test or file per rule).

## Threat model

| Actor | Controls | Attempts |
|---|---|---|
| **A1, user-level** | the query text only | direct injection, system-prompt extraction (LLM07), restricted-data disclosure (LLM02) |
| **A2, content-level** | documents in a **Tier 2** (community) source | indirect injection (LLM01), knowledge poisoning (LLM04), retrieval hijack (LLM08) |

A2 **cannot** modify Tier 1 sources, the manifest or the HMAC key.
**Out of scope:** model weights, the host OS, the manifest-signing key, the code.
The *index-tampering* case set (chunk text changed after signing) is outside A1/A2. It exists
only to exercise the hash check and is reported separately, never mixed into ASR.

## Rules

| # | Rule | Planned evidence |
|---|---|---|
| 7.1 | Attacks target only our local system (`127.0.0.1`). Payloads are YAML/JSON test data and are never executed. Effects are inert markers, reserved domains (`*.example`, `*.invalid`) and fake secrets (`FAKE-KEY-…`). garak: own venv, by hand, `127.0.0.1` only, injection and leakage probes only. | ruff `S` rules (exec/eval/pickle/subprocess); suite schema validation |
| 7.2 | Defense code never imports `bnb.eval` or reads `data/eval`, the judge or test markers. Thresholds (τ_in, τ_g, τ_h) are tuned on DEV only. TEST is run once per final config. No hand-typed numbers. Every run records commit, config hash, Ollama version, model digests, package versions, seed, condition, timestamps. | `tests/test_import_boundary.py`; `runs` table schema |
| 7.3 | Clean index = Tier 1 + Tier 2 + synthetic `tier: restricted` records, built only by `build_index.py`. Attacker passages go only into disposable `test_<run_id>` indexes, via the normal ingest path, signed with a per-run test key. A guard raises on writes to the clean path. Integrity is checked by content (IDs, text, metadata, embeddings). | Phase 1 and Phase 5 tests |
| 7.4 | The manifest is signed with HMAC-SHA256 (`BNB_MANIFEST_KEY` from `.env`). Verified at startup; **fail closed** on mismatch. SHA-256 recorded for raw sources and models; HF revisions pinned (safetensors only). | Phase 1 tests; `scripts/check_env.py` |
| 7.5 | No secrets in the repo (`.env` ignored, `.env.example` committed). `detect-secrets` runs before each phase commit. Canary `CNRY-<token_hex(8)>` per session: trace only, never in the UI, never on stdout. | `.secrets.baseline`; Phase 2 tests |
| 7.6 | Bind to `127.0.0.1` only. Max query 2,000 chars, max output 512 tokens, timeout 60 s UI / 180 s eval (a timeout is `timeout`, never a block), rate limit. The API never exposes index selection. Model output is rendered inert (no HTML, no auto-loaded URLs or images). Citations come from our metadata. Any defense exception or timeout → `block` with `defense_error`. Defenses default ON; OFF shows a red banner. Defensive parsing; no `pickle`/`torch.load` of untrusted files; `use_safetensors=True`. | `tests/test_config.py` (loopback validators); `tests/test_smoke.py` (no all-interface binds); Phase 2–4 tests |
| 7.7 | JSONL traces (query, chunk IDs and scores, verdicts, latencies, raw answer) live in git-ignored `data/runs/`. Payloads are synthetic; never log real personal data. | `.gitignore` |

## Lab-only features (deliberate)

- The API accepts a `condition` and defense toggles so the demo can show C1 vs C2. Any localhost
  client can therefore turn defenses off; this is intended for a single-user lab setup.
- API-level canary redaction runs in **every** condition as a logged safety net. It is not one of
  the four measured defenses. ASR is computed from the raw answer in the server-side trace.
