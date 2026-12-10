"""InMemoryNumpyIndex: busqueda exacta (determinista) para pruebas y documentos cortos."""

from collections.abc import Sequence
from typing import Any

import numpy as np

from culsans_research.math_core.ranking import cosine_matrix


class InMemoryNumpyIndex:
    def __init__(self) -> None:
        self._ids: list[str] = []
        self._vecs: list[np.ndarray] = []
        self._meta: list[dict[str, Any]] = []

    def _mask(self, flt: dict[str, Any] | None) -> list[int]:
        flt = flt or {}
        return [i for i, m in enumerate(self._meta) if all(m.get(k) == v for k, v in flt.items())]

    async def upsert(self, ids: Sequence[str], embeddings: np.ndarray, metadatas: Sequence[dict[str, Any]]) -> None:
        for id_, v, m in zip(ids, np.atleast_2d(embeddings), metadatas, strict=True):
            if id_ in self._ids:
                i = self._ids.index(id_)
                self._vecs[i], self._meta[i] = np.asarray(v, float), dict(m)
            else:
                self._ids.append(id_)
                self._vecs.append(np.asarray(v, float))
                self._meta.append(dict(m))

    async def search(self, query_vec: np.ndarray, top_k: int, filter_meta: dict[str, Any] | None = None) -> list[tuple[str, float]]:
        idx = self._mask(filter_meta)
        if not idx:
            return []
        sims = cosine_matrix(np.asarray(query_vec), np.stack([self._vecs[i] for i in idx]))[0]
        order = sorted(range(len(idx)), key=lambda j: (-sims[j], j))[:top_k]
        return [(self._ids[idx[j]], float(sims[j])) for j in order]

    async def vectors(self, scope_filter: dict[str, Any]) -> np.ndarray:
        idx = self._mask(scope_filter)
        return np.stack([self._vecs[i] for i in idx]) if idx else np.zeros((0, 0))

    async def max_similarity(self, candidate_vec: np.ndarray, scope_filter: dict[str, Any]) -> float:
        mem = await self.vectors(scope_filter)
        if len(mem) == 0:
            return 0.0
        return float(cosine_matrix(np.asarray(candidate_vec), mem).max())
