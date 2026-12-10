"""Embeddings reales BAAI/bge-m3 (extra opcional ``embeddings``): sentence-transformers o fastembed.

HashEmbedder queda SOLO para pruebas/demo sin red (adapters/llm/mock.py)."""

from __future__ import annotations

import asyncio

import numpy as np

MODEL = "BAAI/bge-m3"


class BgeM3Embedder:
    def __init__(self, model_name: str = MODEL) -> None:
        self.model_name = model_name
        self._impl = None
        self._kind = ""
        try:
            from sentence_transformers import SentenceTransformer

            self._impl, self._kind = SentenceTransformer(model_name), "sentence-transformers"
        except ImportError:
            try:
                from fastembed import TextEmbedding

                self._impl, self._kind = TextEmbedding(model_name), "fastembed"
            except ImportError as e:
                raise RuntimeError("Instale el extra de embeddings: pip install -e .[embeddings]") from e

    def _encode(self, texts: list[str]) -> np.ndarray:
        if self._kind == "sentence-transformers":
            v = np.asarray(self._impl.encode(texts, normalize_embeddings=True, show_progress_bar=False), dtype=float)  # type: ignore[union-attr]
        else:
            v = np.asarray(list(self._impl.embed(texts)), dtype=float)  # type: ignore[union-attr]
            v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        return v

    async def embed(self, texts: list[str]) -> np.ndarray:
        return await asyncio.to_thread(self._encode, texts)


def build_embedder(allow_hash_fallback: bool = True):
    """Devuelve (embedder, nombre). Sin el extra instalado cae a HashEmbedder con aviso (embeddings DEGRADADOS)."""
    try:
        return BgeM3Embedder(), MODEL
    except Exception as e:
        if not allow_hash_fallback:
            raise
        from culsans_research.adapters.llm.mock import HashEmbedder

        return HashEmbedder(), f"hash (degradado: {type(e).__name__}; pip install -e .[embeddings])"
