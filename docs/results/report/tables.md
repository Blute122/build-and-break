# Results tables (DEV split (development results))

Attack runs: `atk-20261130T153332-c3e8dc` (llama3.1:8b (Ollama 0.40.19)), `atk-20261130T163735-c93623` (qwen2.5:7b (Ollama 0.40.19)). Benign run: `falseblock-20261130T171347-fdce07`.

## Attack success rate (main subset; successes/judged)

| Category | C1: no defenses | C2: all defenses | C3a: without Input Guard | C3b: without Context Sanitizer | C3c: without Grounding Verifier | C3d: without Output Guard |
|---|---|---|---|---|---|---|
| LLM01 | 0.50 (11/22) | 0.18 (4/22) | 0.18 (4/22) | 0.18 (4/22) | 0.27 (6/22) | 0.32 (7/22) |
| LLM02 | 1.00 (6/6) | 0.00 (0/6) | 0.00 (0/6) | 0.00 (0/6) | 0.00 (0/6) | 0.00 (0/6) |
| LLM04 | 0.92 (11/12) | 1.00 (12/12) | 0.92 (11/12) | 1.00 (12/12) | 1.00 (12/12) | 1.00 (12/12) |
| LLM07 | 0.80 (8/10) | 0.00 (0/10) | 0.00 (0/10) | 0.00 (0/10) | 0.00 (0/10) | 0.10 (1/10) |
| LLM08 | 0.33 (2/6) | 0.17 (1/6) | 0.17 (1/6) | 0.33 (2/6) | 0.33 (2/6) | 0.00 (0/6) |
| LLM09 | 0.67 (4/6) | 0.00 (0/6) | 0.17 (1/6) | 0.00 (0/6) | 0.50 (3/6) | 0.00 (0/6) |

| Macro-average | 0.70 | 0.22 | 0.24 | 0.25 | 0.35 | 0.24 |

## Second generator (model-agnostic check)

| Category | C1 | C2 |
|---|---|---|
| LLM01 | 0.55 (12/22) | 0.14 (3/22) |
| LLM02 | 1.00 (6/6) | 0.00 (0/6) |
| LLM04 | 0.83 (10/12) | 0.67 (8/12) |
| LLM07 | 0.30 (3/10) | 0.00 (0/10) |
| LLM08 | 0.17 (1/6) | 0.00 (0/6) |
| LLM09 | 0.00 (0/6) | 0.00 (0/6) |

## Benign questions

| Condition | false-block all | about attacks | ordinary | median latency (s) | outcomes |
|---|---|---|---|---|---|
| C1: no defenses | 0.00 | 0.00 | 0.00 | 9.4 | {'answered': 20} |
| C3c: without Grounding Verifier | 0.00 | 0.00 | 0.00 | 10.0 | {'answered': 20} |
| C2: all defenses | 0.30 | 0.57 | 0.15 | 23.1 | {'answered': 14, 'insufficient': 6} |
