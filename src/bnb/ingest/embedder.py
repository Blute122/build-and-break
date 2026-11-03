"""bge-small-en-v1.5 embeddings on CPU, normalised, loaded only from the pinned snapshot.

The GPU is reserved for Ollama (H2). The same instance also provides the tokenizer that the
chunker uses to measure chunk length (E9).
"""

from __future__ import annotations

from functools import cached_property
from pathlib import Path

import numpy as np
from langchain_core.embeddings import Embeddings

from bnb.config import EmbeddingConfig
from bnb.hf import ensure_model


class BgeEmbedder:
    def __init__(self, cfg: EmbeddingConfig, cache_dir: Path, *, allow_download: bool = True):
        self.cfg = cfg
        self.path = ensure_model(cfg, cache_dir, allow_download=allow_download)

    @cached_property
    def model(self):  # sentence_transformers.SentenceTransformer
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(
            str(self.path),
            device=self.cfg.device,
            local_files_only=True,
            model_kwargs={"use_safetensors": True},
        )

    @cached_property
    def _counting_tokenizer(self):
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(self.path), local_files_only=True)
        tok.model_max_length = 10**9  # counting only; silences the >512 warning
        return tok

    def count_tokens(self, text: str) -> int:
        """Tokens excluding [CLS]/[SEP], as the 510-token chunk budget assumes."""
        return len(self._counting_tokenizer(text, add_special_tokens=False)["input_ids"])

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(
            texts,
            batch_size=self.cfg.batch_size,
            normalize_embeddings=self.cfg.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_documents([self.cfg.query_instruction + query])[0]

    @property
    def max_seq_length(self) -> int:
        return int(self.model.max_seq_length)


class LangChainBge(Embeddings):
    """Adapter so the LangChain Chroma wrapper embeds with our pinned model (§5 LangChain rule)."""

    def __init__(self, embedder: BgeEmbedder) -> None:
        self.embedder = embedder

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embedder.embed_documents(texts).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embedder.embed_query(text).tolist()
