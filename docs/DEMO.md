# Live demo

The full demo script is written in Phase 10. This file fixes one rule now, because it decides
which numbers are valid.

## Demo settings vs. reported settings

| | Live demo | Reported results |
|---|---|---|
| Settings | `config/settings.yaml` **+ overlay** `config/settings.demo.yaml` (`BNB_SETTINGS=config/settings.demo.yaml`) | `config/settings.yaml` only, no overlay |
| GPU split (`ollama.num_gpu`) | may be lower (30 of 33 layers for llama3.1:8b), leaving VRAM for the browser, Streamlit and screen sharing | pinned to the full layer count (33 for llama3.1:8b, 29 for qwen2.5:7b) |
| GPU guard (`ollama.require_full_gpu`) | off: a partial split is allowed | on: the run aborts unless the model is 100% in VRAM, checked before starting and after every generation |
| Temperature | 0.2 (UI mode) | 0 (eval mode, in-process) |

- **Nothing measured with the demo overlay is a result.** The overlay changes the config hash
  that every trace records, so a demo trace can always be told apart from a reported run.
- Reported runs (attack runner, benchmark, experiments) are started from `scripts/` with
  `settings.yaml`. Never set `BNB_SETTINGS` for them.
- A lower GPU split changes model outputs even at temperature 0. That is acceptable for a live
  demo and not acceptable for results.

## Starting the demo stack

```powershell
$env:OLLAMA_HOST = "127.0.0.1:11434"; $env:OLLAMA_MAX_LOADED_MODELS = "1"; ollama serve
$env:BNB_SETTINGS = "config/settings.demo.yaml"
.venv\Scripts\python.exe -m uvicorn bnb.api.server:app --host 127.0.0.1 --port 8000
.venv\Scripts\python.exe -m streamlit run src/bnb/ui/chat_app.py --server.address 127.0.0.1
```
