"""StateRepositoryPort y VectorIndexPort."""

from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np

from culsans_research.domain.schemas import ScientificVerdict, TraceEvent
from culsans_research.domain.state import ResearchRunState


class VectorIndexPort(Protocol):
    async def upsert(self, ids: Sequence[str], embeddings: np.ndarray, metadatas: Sequence[dict[str, Any]]) -> None: ...

    async def search(
        self, query_vec: np.ndarray, top_k: int, filter_meta: dict[str, Any] | None = None
    ) -> list[tuple[str, float]]: ...

    async def max_similarity(self, candidate_vec: np.ndarray, scope_filter: dict[str, Any]) -> float: ...

    async def vectors(self, scope_filter: dict[str, Any]) -> np.ndarray: ...


class StateRepositoryPort(Protocol):
    async def save_checkpoint(self, state: ResearchRunState) -> None: ...
    async def append_trace_events(self, events: Sequence[TraceEvent]) -> None: ...
    async def save_verdict(self, verdict: ScientificVerdict) -> None: ...
