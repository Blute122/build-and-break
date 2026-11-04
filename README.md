# Build-and-Break

A security-domain RAG assistant with a model-agnostic defense layer, red-teamed against the
OWASP Top 10 for LLM Applications (2025). See `CLAUDE.md` (spec), `BUILD_PHASES.md` (plan),
`PROGRESS.md` (status). The full README is written in Phase 10.

## Setup (Windows, Python 3.11)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --no-deps --require-hashes -r requirements-torch.txt
.venv\Scripts\python.exe -m pip install --require-hashes -r requirements.txt
.venv\Scripts\python.exe -m pip install -e . --no-deps --no-build-isolation   # bnb, editable
copy .env.example .env   # then set BNB_MANIFEST_KEY
```

Ollama (installed separately) must run on localhost with one loaded model at a time:

```powershell
# OLLAMA_MODELS only if your models are not in the default ~/.ollama (e.g. E:\ollama-models).
$env:OLLAMA_HOST = "127.0.0.1:11434"; $env:OLLAMA_MAX_LOADED_MODELS = "1"; ollama serve
ollama pull llama3.1:8b
ollama pull qwen2.5:7b
```

Check the environment, then run the tests:

```powershell
.venv\Scripts\python.exe scripts\check_env.py
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m ruff check .
```

Built with Llama.
