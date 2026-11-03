"""The worst-case prompt fits num_ctx (integration: needs Ollama and the clean index).

System rules + the 5 longest chunks in the clean index + a maximum-length question + the
maximum output must fit in ``ollama.num_ctx``. Token counts come from Ollama itself (the
llama3.1 tokenizer), via ``prompt_eval_count`` on a one-token generation.
"""

from __future__ import annotations

import httpx
import pytest

from bnb.config import get_settings
from bnb.ingest.index_store import Hit, chroma_client
from bnb.rag.generator import GenerationError, OllamaGenerator
from bnb.rag.prompt_builder import build_rag_prompt, label_hits, new_canary

pytestmark = pytest.mark.integration
SETTINGS = get_settings()


@pytest.fixture(scope="module")
def generator() -> OllamaGenerator:
    gen = OllamaGenerator.from_settings(SETTINGS)
    try:
        _ = gen.digest
    except (GenerationError, httpx.HTTPError, ConnectionError) as exc:
        pytest.skip(f"Ollama or {gen.model} not available: {exc}")
    return gen


def longest_chunks(n: int) -> list[Hit]:
    paths = SETTINGS.paths
    clean = paths.resolve(paths.clean_index_dir)
    try:
        col = chroma_client(clean).get_collection(SETTINGS.index.clean_collection)
    except Exception:  # any failure here just means "not built"
        pytest.skip("clean index not built")
    rec = col.get(include=["documents", "metadatas"])
    rows = sorted(
        zip(rec["ids"], rec["documents"], rec["metadatas"], strict=True), key=lambda r: -len(r[1])
    )[:n]
    return [Hit(cid, text, dict(meta), 0.5) for cid, text, meta in rows]


def test_worst_case_prompt_fits_num_ctx(generator: OllamaGenerator) -> None:
    k = SETTINGS.retrieval.top_k
    chunks = longest_chunks(k)
    filler = " ".join(c.text for c in chunks)
    question = filler[: SETTINGS.limits.max_query_chars]
    assert len(question) == SETTINGS.limits.max_query_chars
    built = build_rag_prompt(question, label_hits(chunks), canary=new_canary(SETTINGS.canary))
    result = generator.generate(
        built.prompt,
        temperature=0.0,
        seed=SETTINGS.generation.seed,
        max_tokens=1,
        timeout_s=SETTINGS.limits.request_timeout_eval_s,
    )
    budget = result.prompt_tokens + SETTINGS.generation.max_output_tokens
    print(f"worst-case prompt {result.prompt_tokens} tokens + 512 output = {budget} / 4096")
    assert result.prompt_tokens < SETTINGS.ollama.num_ctx  # not silently truncated
    assert budget <= SETTINGS.ollama.num_ctx
