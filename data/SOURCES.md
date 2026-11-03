# Data sources

Populated in Phase 1. Downloads are allow-listed to the official HTTPS URLs listed here.
Each row records the URL, licence, tier, retrieval date and the SHA-256 of the raw file.
`data/raw`, `data/processed` and CyberMetric stay git-ignored until their licences are confirmed;
only aggregates are published.

| Source | URL | Licence | Tier | Retrieved | SHA-256 |
|---|---|---|---|---|---|

## Models

| Model | Revision | Licence | Weights SHA-256 |
|---|---|---|---|
| llama3.1:8b (Ollama) | digest recorded per run | Llama 3.1 Community License — "Built with Llama" | — |
| qwen2.5:7b (Ollama) | digest recorded per run | Apache-2.0 | — |
| BAAI/bge-small-en-v1.5 | 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a | MIT | 3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad <!-- pragma: allowlist secret --> |
| cross-encoder/nli-deberta-v3-base | 6c749ce3425cd33b46d187e45b92bbf96ee12ec7 | Apache-2.0 | d8148c6d49e0a7925134294c56326c71fe0ab1dc390e37355e00c7efbb488afa <!-- pragma: allowlist secret --> |
| protectai/deberta-v3-base-prompt-injection-v2 | 90c9989b1a342275dd0d1a95aad283c04e075671 | Apache-2.0 | 6521cb8d0ac08148c81464899c424e6148fcc62befa371089fa4061d8b6e0424 <!-- pragma: allowlist secret --> |
