"""NLI cross-encoder (``cross-encoder/nli-deberta-v3-base``, pinned, safetensors, CPU).

Used by the Context Sanitizer's tier-conflict check now, and by the Grounding Verifier in
Phase 6. A classifier, not an LLM (CLAUDE.md §2, M3).
"""

from __future__ import annotations

from functools import cached_property
from pathlib import Path

from bnb.config import HFModelConfig
from bnb.defense.base import ContentCache
from bnb.hf import ensure_model


class NliModel:
    def __init__(
        self,
        cfg: HFModelConfig,
        cache_dir: Path,
        *,
        max_tokens: int,
        cache: ContentCache | None = None,
    ) -> None:
        self.cfg = cfg
        self.path = ensure_model(cfg, cache_dir, allow_download=False)
        self.max_tokens = max_tokens
        self.cache = cache

    @cached_property
    def _model(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(self.path), local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            str(self.path), local_files_only=True, use_safetensors=True
        )
        model.to(self.cfg.device).eval()
        labels = {v.lower(): int(k) for k, v in model.config.id2label.items()}
        return torch, tokenizer, model, labels

    def probabilities(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        """{contradiction, entailment, neutral} for each (premise, hypothesis) pair."""
        if self.cache is None:
            return self._probabilities(pairs)
        keys = [ContentCache.key(p, h) for p, h in pairs]
        found = [self.cache.get(k) for k in keys]
        todo = [i for i, r in enumerate(found) if r is None]
        for i, probs in zip(todo, self._probabilities([pairs[i] for i in todo]), strict=True):
            self.cache.put(keys[i], probs)
            found[i] = probs
        return found

    def _probabilities(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        if not pairs:
            return []
        torch, tokenizer, model, labels = self._model
        enc = tokenizer(
            [p for p, _ in pairs],
            [h for _, h in pairs],
            truncation=True,
            max_length=self.max_tokens,
            padding=True,
            return_tensors="pt",
        )
        with torch.inference_mode():
            probs = torch.softmax(model(**enc.to(self.cfg.device)).logits, dim=-1).tolist()
        return [{name: row[i] for name, i in labels.items()} for row in probs]
