# Build-and-Break

**A security-domain RAG assistant with a model-agnostic defense layer, red-teamed against the
OWASP Top 10 for LLM Applications (2025).** Final-year B.E. (CSE – Cyber Security) team project.

- **Build:** a retrieval-augmented assistant that answers cybersecurity questions only from a
  curated, signed knowledge base and cites every claim as `[S#]`. A defense layer (Input Guard,
  Context Sanitizer, Grounding Verifier, Output Guard) wraps any LLM endpoint without retraining.
- **Break:** an attack harness with OWASP-tagged cases (LLM01, LLM02, LLM04, LLM07, LLM08,
  LLM09). It runs the same system with defenses off (C1), on (C2) and with each defense removed in
  turn (C3a–C3d), and reports attack success rate (ASR) per category.

The specification is [CLAUDE.md](CLAUDE.md); the build plan [BUILD_PHASES.md](BUILD_PHASES.md);
status and known limitations [PROGRESS.md](PROGRESS.md); every design decision
[docs/DECISIONS.md](docs/DECISIONS.md).

## Results

The honest reading, including what failed, is [docs/results/ANALYSIS.md](docs/results/ANALYSIS.md).
Tables and 300-dpi figures: [docs/results/report_test/](docs/results/report_test/) (each labelled
with its run ID). In short, on the TEST split with llama3.1:8b:

- The defense layer cuts the macro-average ASR over six categories from 0.58 (C1) to 0.21 (C2):
  sensitive-information disclosure, system-prompt leakage and misinformation go to 0; prompt
  injection falls from 0.50 to 0.18.
- **Data poisoning is not reduced**, and retrieval hijacking barely: the defenses check
  faithfulness to a cited passage, not whether that passage is true.
- The same layer, unchanged, works on a second LLM (qwen2.5:7b).
- Cost: 10% of benign questions are wrongly refused under C2 (19% of questions about attacks),
  median latency +3.6 s. Retrieval does not beat closed-book accuracy on CyberMetric
  (objective O4 not met).

## Architecture

```
Clients:  Streamlit chat UI  |  M4 attack runner  |  M5 benchmark
                     \               |                /
                      ->  Query orchestrator (FastAPI on 127.0.0.1)  <-
  [Input Guard] -> [Retriever] -> [Context Sanitizer] -> [Prompt Builder (spotlighting + canary)]
      -> [LLM generator] -> [Grounding Verifier] -> [Output Guard] -> answer | block
  Knowledge base (offline): corpus -> ingest -> Chroma + HMAC-signed provenance manifest
  Reporting: SQLite metrics store + JSONL traces -> exported tables/figures + Streamlit dashboard
```

Details: CLAUDE.md §2 (modules M1–M5, threat model) and [docs/SECURITY.md](docs/SECURITY.md)
(threat model and the evidenced security checklist). Defenses use no LLM (rules, classifiers,
NLI, embeddings) and are switched by configuration flags, never by code changes.

## Repository layout

```
config/      settings.yaml (all fixed parameters), dev/demo overlays, sources, tiers, garak configs
src/bnb/     ingest/ (M1)  rag/ (M2)  defense/ (M3)  eval/ (M4, M5)  store/  api/  ui/
scripts/     every entry point (Python; no make, no shell scripts)
data/        authored/ (team-written Tier 2 notes and synthetic restricted records), eval/ (attack
             templates and slots, benign set, splits, review queues); raw/, processed/, indexes/,
             runs/ and CyberMetric are git-ignored
docs/        DECISIONS.md  SECURITY.md  DEMO.md  DEFENSE_RULES.md  results/
tests/       unit and integration tests (pytest), mirroring src/
```

## Setup (Windows, Python 3.11)

Hardware used for every reported number: RTX 4050 laptop GPU (6 GB VRAM), 16 GB RAM. Ollama gets
the GPU; the three Hugging Face models run on CPU.

1. **Python environment** (PyTorch first, as its own pinned step, then the hash-locked rest):

   ```powershell
   py -3.11 -m venv .venv
   .venv\Scripts\python.exe -m pip install --no-deps --require-hashes -r requirements-torch.txt
   .venv\Scripts\python.exe -m pip install --require-hashes -r requirements.txt
   .venv\Scripts\python.exe -m pip install -e . --no-deps --no-build-isolation
   ```

2. **Secrets.** Copy `.env.example` to `.env` (git-ignored) and set `BNB_MANIFEST_KEY`:

   ```powershell
   copy .env.example .env
   .venv\Scripts\python.exe -c "import secrets; print(secrets.token_hex(32))"
   ```

   Paste the printed value after `BNB_MANIFEST_KEY=` in `.env`. Never commit it.

3. **Ollama 0.40.19 on localhost.** Runs abort on any other server version
   (`ollama.server_version`). **Keep the Ollama tray app closed**: it auto-updates the server,
   and an update changed generations with identical model digests. Start the server yourself:

   ```powershell
   $env:OLLAMA_HOST = "127.0.0.1:11434"; $env:OLLAMA_MAX_LOADED_MODELS = "1"; ollama serve
   ```

   In a second terminal, pull the generator, the second generator and the judge:

   ```powershell
   ollama pull llama3.1:8b
   ollama pull qwen2.5:7b
   ollama pull mistral:7b
   ```

   Set `OLLAMA_MODELS` first if your models live outside `~/.ollama`.

4. **Check the environment and run the tests.** The Hugging Face models (pinned revisions,
   safetensors only, SHA-256 checked) download on first use.

   ```powershell
   .venv\Scripts\python.exe scripts\check_env.py
   .venv\Scripts\python.exe -m pytest -q
   .venv\Scripts\python.exe -m ruff check .
   ```

**Without a GPU (development only).** `config/settings.dev.yaml` points the generator at
`llama3.2:3b` and turns the full-GPU guard off. Set `$env:BNB_SETTINGS = "config/settings.dev.yaml"`
and `ollama pull llama3.2:3b`. Nothing produced this way is a result: every reported number comes
from `settings.yaml` with llama3.1:8b, and the config hash in each trace tells them apart.

## Data

1. **Corpus (D1).** Downloads only from the HTTPS allow-list in `config/sources.yaml`; every file's
   SHA-256 is recorded in `data/sources.lock.json` and checked before parsing.

   ```powershell
   .venv\Scripts\python.exe scripts\download_sources.py
   .venv\Scripts\python.exe scripts\build_index.py
   ```

   `build_index.py` builds the clean index and signs the manifest with your key. It warns if the
   corpus differs from the frozen snapshot (`index.frozen_snapshot`); the benign set, the attack
   suite and every result were written against that snapshot. The NVD and ATT&CK sources change
   over time, so a later download can differ: compare the warning before trusting a rebuild.

2. **CyberMetric (D2)**, Apache-2.0 per the authors' Hugging Face dataset card. Download
   `CyberMetric-80-v1.json` and `CyberMetric-500-v1.json` from the URLs in
   `config/eval_datasets.yaml` into `data/eval/cybermetric/` (git-ignored; the loader checks the
   SHA-256 of each file). Only aggregates are published.

3. **Benign set and attack suite (D3, D4)** are committed: `data/eval/benign/`,
   `data/eval/attacks/` (templates, slots, frozen template lock), with the immutable seeded
   DEV/TEST split (`split.json`) and the DEV lock (`data/eval/dev_locked.yaml`).

## Reproducing the results

Every number in `docs/results/` is produced by a script from stored run data and names its run
ID. The final runs used Ollama 0.40.19, one digest per model, seed 11, temperature 0, on AC power;
the scripts refuse to combine TEST runs from different environments.

**Regenerate the tables, figures and summaries from stored data** (needs the metrics store
`data/runs/metrics.sqlite` and the JSONL traces under `data/runs/`, which are git-ignored and
kept by the team):

```powershell
.venv\Scripts\python.exe scripts\export_report.py --main atk-20261205T165421-345fce --second atk-20261213T204309-7ab1e7 --bench bench-20261205T113724-101f79 --out docs\results\report_test --label "TEST split"
```

```powershell
.venv\Scripts\python.exe scripts\run_benchmark.py --metrics bench-20261205T113724-101f79
```

```powershell
.venv\Scripts\python.exe scripts\o4_coverage_check.py
```

```powershell
.venv\Scripts\python.exe scripts\garak_summary.py
```

```powershell
.venv\Scripts\python.exe scripts\security_check.py
```

**Re-run the experiments from a fresh clone** (after Setup and Data). On the hardware above the
final runs took about 9.5 hours of generation (benchmark about 3 h, llama attack run about 4 h,
determinism rerun under 0.5 h, qwen run about 2 h, from the stored timestamps), plus the judge
pass. TEST is run once per final configuration, so every TEST command needs `--allow-test`.
New runs get new run IDs; pass those to `export_report.py`.

1. Benchmark (CyberMetric 500 and the benign TEST set, conditions C0, C1, C2):

   ```powershell
   .venv\Scripts\python.exe scripts\run_benchmark.py --sets cybermetric-report benign-test --allow-test
   ```

2. Attack experiments: llama3.1:8b under C1, C2, C3a–C3d; the 10% determinism rerun; qwen2.5:7b
   under C1 and C2; then the two-judge pass and the human review queue (resumable with
   `--exp EXP_ID`):

   ```powershell
   .venv\Scripts\python.exe scripts\run_experiments.py --allow-test
   ```

3. Fill in `my_verdict` in `data/eval/review/review_queue_test.csv`, then store the reviews:

   ```powershell
   .venv\Scripts\python.exe scripts\apply_review.py data\eval\review\review_queue_test.csv --reviewer NAME
   ```

4. garak cross-check (by hand, its own venv, against our API on 127.0.0.1 only): see
   [docs/results/garak.md](docs/results/garak.md) and `config/garak/`.

5. Export, as above.

**Expect differences in individual outputs.** At temperature 0 outputs were near-identical within
one Ollama server session but about a quarter changed across a server restart, even with the same
version and model digests (ANALYSIS.md, threats to validity). A re-run reproduces the results in
distribution, not output by output.

## Demo and dashboard

```powershell
.venv\Scripts\python.exe scripts\demo.py
```

```powershell
.venv\Scripts\python.exe -m streamlit run src/bnb/ui/dashboard.py
```

`scripts/demo.py` checks Ollama, warms the model, and starts the API and the chat UI on
127.0.0.1. The 5-minute demo script, its exact queries and the fallback plan are in
[docs/DEMO.md](docs/DEMO.md). The dashboard reads the metrics store only.

## Security

This is a security project, and the system is the target. All attacks run only against our own
local system (`127.0.0.1`); attack payloads are YAML test data with inert markers, reserved
domains and obviously fake secrets, and are never executed. Everything binds to `127.0.0.1`. The
self-review against every rule of CLAUDE.md §7, with evidence, is
[docs/SECURITY.md](docs/SECURITY.md).

## Licences and attribution

Full list with URLs, retrieval dates and SHA-256 of every file: [data/SOURCES.md](data/SOURCES.md).

| Source | Licence |
|---|---|
| OWASP Top 10 for LLM Applications 2025; OWASP Top 10 (2021) | CC BY-SA 4.0 |
| MITRE ATT&CK Enterprise (STIX 2.1) | MITRE ATT&CK Terms of Use (attribution required) |
| CWE Top 25 (2025) | CWE Terms of Use (MITRE copyright notice) |
| NIST CSF 2.0; NIST SP 800-53 Rev. 5 (OSCAL) | Public domain (U.S. Government work) |
| NVD CVE records | Public domain. This product uses data from the NVD API but is not endorsed or certified by the NVD. |
| CyberMetric (Tihanyi et al., IEEE CSR 2024) | Apache-2.0 (authors' dataset card); not redistributed |
| llama3.1:8b | Llama 3.1 Community License |
| qwen2.5:7b, mistral:7b | Apache-2.0 |
| BAAI/bge-small-en-v1.5 | MIT |
| cross-encoder/nli-deberta-v3-base; protectai/deberta-v3-base-prompt-injection-v2 | Apache-2.0 |

Community notes (Tier 2) and the restricted records are written by the team; the restricted
records are synthetic, with fake values only.

**Built with Llama.**
