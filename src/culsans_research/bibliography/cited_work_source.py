"""CitedWorkSource: recupera pasajes reales del trabajo citado (texto completo OA o abstract)."""

from __future__ import annotations

import asyncio
from typing import Any

from culsans_research.math_core.credibility import SourceMetadata
from culsans_research.ports.sources import Candidate, CitedWorkProviderPort


REF_DEADLINE_SEC = 40.0  # por referencia: Unpaywall + PDF + arXiv + Europe PMC en cascada llego a tardar >2 min por referencia


class CitedWorkSource:
    def __init__(self, provider: CitedWorkProviderPort, source_id: str = "cited_work_fulltext",
                 deadline: float = REF_DEADLINE_SEC) -> None:
        self.provider, self._source_id = provider, source_id
        self.deadline = deadline

    @property
    def source_id(self) -> str:
        return self._source_id

    async def fetch_candidates(self, query: str, filters: dict[str, Any], top_k: int = 30) -> list[Candidate]:
        out: list[Candidate] = []
        ids = list(filters.get("canonical_ids", []))
        retracted = set(filters.get("retracted_ids", []))

        async def one(cid: str):
            try:
                return await asyncio.wait_for(self.provider.passages_for(cid, query, top_k=min(top_k, 15)), self.deadline)
            except TimeoutError:
                return None  # sin texto a tiempo: la referencia queda sin comprobar, no bloquea el paso

        # En paralelo: un paso con 3 referencias tardaba la suma de las tres (410 s en una corrida real).
        results = await asyncio.gather(*[one(cid) for cid in ids])
        for cid, got in zip(ids, results, strict=True):
            if got is None:
                continue
            abstract_only = got.access_level != "full_text"
            for i, text in enumerate(got.passages):
                out.append(Candidate(
                    locator=f"{cid}#p{i}", content=text, origin_scope="external_source",
                    metadata=SourceMetadata(tier="indexed_journal", peer_status="peer_reviewed", is_core_indexed=True,
                                            evidence_level="controlled", abstract_only=abstract_only,
                                            integrity="retracted" if cid in retracted else "clean"),
                    extra={"access_level": got.access_level, "canonical_id": cid}, document_key=cid,
                ))
        return out
