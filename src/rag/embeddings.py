"""SentenceTransformers embedding function for ChromaDB."""

from __future__ import annotations

import os
import re
from typing import Any

import numpy as np
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings, Space
from chromadb.utils.embedding_functions import register_embedding_function

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


@register_embedding_function
class ZiroSentenceTransformerEF(EmbeddingFunction[Documents]):
    """ChromaDB EmbeddingFunction backed by SentenceTransformers (all-MiniLM-L6-v2)."""

    _model_cache: dict[str, Any] = {}

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        if model_name not in self._model_cache:
            from sentence_transformers import SentenceTransformer

            try:
                self._model_cache[model_name] = SentenceTransformer(
                    model_name, local_files_only=True
                )
            except Exception:
                self._model_cache[model_name] = SentenceTransformer(model_name)
        self._model = self._model_cache[model_name]

    def __call__(self, input: Documents) -> Embeddings:
        texts = [re.sub(r"\s+", " ", doc or "").strip() for doc in input]
        vectors = self._model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32).tolist()

    @staticmethod
    def name() -> str:
        return "ziro_sentence_transformer"

    def default_space(self) -> Space:
        return "cosine"

    def get_config(self) -> dict[str, Any]:
        return {"model_name": self.model_name}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "ZiroSentenceTransformerEF":
        return ZiroSentenceTransformerEF(
            model_name=str(config.get("model_name", "all-MiniLM-L6-v2"))
        )
