"""BibliographicLookupPort sobre Semantic Scholar (3.a fuente de resolucion de referencias, tras Crossref y OpenAlex).

Por DOI (``/paper/DOI:<doi>``) y por titulo (``/paper/search``). Respeta 429 / Retry-After (via ``CachedHttp``); la clave
``SEMANTIC_SCHOLAR_API_KEY`` es opcional (cabecera ``x-api-key``)."""

from __future__ import annotations

import os
import re
from typing import Any

from culsans_research.adapters.http import CachedHttp
from culsans_research.ports.sources import WorkMetadata

S2 = "https://api.semanticscholar.org/graph/v1"
FIELDS = "title,authors,year,externalIds"
_DOI = re.compile(r"10\.\d{4,9}/\S+", re.IGNORECASE)


def _work(p: dict[str, Any]) -> WorkMetadata:
    ext = p.get("externalIds") or {}
    doi = (ext.get("DOI") or "").lower()
    ident = doi or (f"arXiv:{ext['ArXiv']}" if ext.get("ArXiv") else f"s2:{p.get('paperId', '')}")
    return WorkMetadata(canonical_id=ident, title=p.get("title") or "",
                        authors=[(a.get("name") or "") for a in p.get("authors") or []], year=p.get("year"))


class SemanticScholarLookup:
    def __init__(self, http: CachedHttp, api_key: str | None = None) -> None:
        self.http = http
        self.api_key = api_key or os.environ.get("SEMANTIC_SCHOLAR_API_KEY")

    def _headers(self) -> dict[str, str] | None:
        return {"x-api-key": self.api_key} if self.api_key else None

    async def by_identifier(self, doi_or_id: str) -> WorkMetadata | None:
        m = _DOI.search(doi_or_id)
        key = f"DOI:{m.group(0).rstrip('.,;)')}" if m else (f"ARXIV:{doi_or_id.split(':')[-1]}" if "arxiv" in doi_or_id.lower() else None)
        if key is None:
            return None
        d = await self.http.get_json(f"{S2}/paper/{key}", {"fields": FIELDS}, headers=self._headers())
        return _work(d) if d else None

    async def search(self, title: str, first_author: str | None, year: int | None) -> list[WorkMetadata]:
        d = await self.http.get_json(f"{S2}/paper/search", {"query": title[:300], "limit": 5, "fields": FIELDS},
                                     headers=self._headers())
        return [_work(p) for p in (d or {}).get("data", []) or []]
