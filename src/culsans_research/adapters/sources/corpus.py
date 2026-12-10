"""Brazos externos de contraste: ``academic_corpus`` (OpenAlex -> Semantic Scholar -> Crossref) y ``web_search`` (Tavily).

* Las consultas son SIEMPRE palabras clave tecnicas en ingles (3-6 terminos, sin signos ni verbos meta).
* ``ExternalCorpusUnavailableError``: el corpus externo cayo (OpenAlex, Semantic Scholar y Crossref); el llamador debe
  degradar a ``--internal-only`` (veredicto como maximo "inconclusive"); NUNCA se simula haber contrastado.
* Tavily solo se usa si hay TAVILY_API_KEY: no se simula disponibilidad.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from typing import Any

from culsans_research.adapters.http import CachedHttp, HttpUnavailable, contact_email
from culsans_research.math_core.credibility import (
    SourceMetadata,
    openalex_abstract_text,
    source_metadata_from_openalex,
)
from culsans_research.ports.sources import Candidate

OPENALEX = "https://api.openalex.org"
S2 = "https://api.semanticscholar.org/graph/v1"
CROSSREF = "https://api.crossref.org"
TAVILY = "https://api.tavily.com/search"


class ExternalCorpusUnavailableError(RuntimeError):
    """OpenAlex y Semantic Scholar (y el respaldo Crossref) no responden: no se puede contrastar con literatura."""


_STOP = set(["a", "an", "the", "and", "or", "of", "in", "on", "for", "to", "with", "by", "from", "at", "as", "is", "are", "was", "were", "be", "been", "being", "this", "that", "these", "those", "it", "its", "their", "we", "our", "you", "your", "they", "he", "she", "not", "no", "nor", "than", "then", "so", "such", "can", "could", "may", "might", "will", "would", "should", "shall", "do", "does", "did", "done", "has", "have", "had", "having", "into", "over", "under", "between", "among", "about", "above", "below", "up", "down", "out", "off", "per", "via", "vs", "using", "used", "use", "based", "de", "la", "el", "los", "las", "un", "una", "unos", "unas", "y", "o", "u", "en", "con", "por", "para", "del", "al", "que", "se", "su", "sus", "lo", "le", "les", "es", "son", "fue", "fueron", "ser", "como", "mas", "pero", "sino", "sobre", "entre", "desde", "hasta", "cada", "todo", "toda", "todos", "todas", "este", "esta", "estos", "estas", "ese", "esa", "esos", "esas", "muy", "tambien"])
_META = set(["show", "shows", "showed", "shown", "demonstrate", "demonstrates", "demonstrated", "propose", "proposes", "proposed", "present", "presents", "presented", "study", "studies", "paper", "papers", "article", "work", "works", "result", "results", "find", "finds", "found", "report", "reports", "reported", "evaluate", "evaluates", "evaluated", "claim", "claims", "claimed", "approach", "method", "methods", "novel", "new", "significantly", "significant", "achieve", "achieves", "achieved", "improve", "improves", "improved", "outperform", "outperforms", "obtain", "obtains", "obtained", "authors", "afirmacion", "afirmaciones", "documento", "estudio", "trabajo", "resultados", "metodo", "muestra", "demuestra", "propone", "presenta", "consistente", "internamente", "literatura", "externa", "respalda"])


def extract_keywords(text: str, n: int = 6, min_n: int = 3) -> list[str]:
    """3-6 palabras clave tecnicas: sin signos, sin palabras vacias ni verbos meta; orden por frecuencia y aparicion."""
    toks = [t for t in re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}", text.lower())]
    toks = [t.strip("-") for t in toks]
    keep = [t for t in toks if len(t) >= 4 and t not in _STOP and t not in _META]
    freq = Counter(keep)
    first = {t: i for i, t in reversed(list(enumerate(keep)))}
    ranked = sorted(freq, key=lambda t: (-freq[t], first[t]))
    out = ranked[:n]
    if len(out) < min_n:  # texto muy corto: relaja la longitud minima
        extra = [t for t in dict.fromkeys(toks) if t not in _STOP and t not in _META and t not in out]
        out += extra[: min_n - len(out)]
    return out


def _openalex_params(kws: list[str], per_page: int) -> dict[str, Any]:
    p: dict[str, Any] = {
        "search": " ".join(kws), "per_page": per_page,
        "select": ("id,doi,title,display_name,publication_year,type,abstract_inverted_index,cited_by_count,fwci,"
                   "is_retracted,primary_location,locations"),
    }
    if contact_email():
        p["mailto"] = contact_email()
    if os.environ.get("OPENALEX_API_KEY"):
        p["api_key"] = os.environ["OPENALEX_API_KEY"]
    return p


def _clean_doi(d: str | None) -> str | None:
    if not d:
        return None
    return re.sub(r"^https?://(dx\.)?doi\.org/", "", d, flags=re.IGNORECASE).lower()


class OpenAlexCorpusSource:
    """Brazo ``academic_corpus``: 15 resultados -> (RRF -> MMR 5 en el retriever)."""

    def __init__(self, http: CachedHttp, source_id: str = "academic_corpus", per_page: int = 15) -> None:
        self.http, self._source_id, self.per_page = http, source_id, per_page

    @property
    def source_id(self) -> str:
        return self._source_id

    async def fetch_candidates(self, query: str, filters: dict[str, Any], top_k: int = 15) -> list[Candidate]:
        kws = filters.get("keywords") or extract_keywords(filters.get("keywords_text") or query)
        if not kws:
            return []
        n = min(top_k, self.per_page)
        errors: list[str] = []
        for name, fn in (("openalex", self._openalex), ("semantic_scholar", self._s2), ("crossref", self._crossref)):
            try:
                return (await fn(kws, n))[:n]
            except HttpUnavailable as e:
                errors.append(f"{name}: {e}")
        raise ExternalCorpusUnavailableError("; ".join(errors))

    async def _openalex(self, kws: list[str], n: int) -> list[Candidate]:
        data = await self.http.get_json(f"{OPENALEX}/works", _openalex_params(kws, n), timeout=8.0)
        out: list[Candidate] = []
        for w in (data or {}).get("results", []) or []:
            title = w.get("title") or w.get("display_name") or ""
            abstract = openalex_abstract_text(w)
            if not (title or abstract):
                continue
            doi = _clean_doi(w.get("doi"))
            ident = doi or str(w.get("id") or "")
            out.append(Candidate(
                locator=ident, content=f"{title}. {abstract}".strip(), origin_scope="external_source",
                metadata=source_metadata_from_openalex(w, abstract_only=True), document_key=ident,
                extra={"access_level": "abstract_only", "title": title, "canonical_id": ident},
            ))
        return out

    async def _s2(self, kws: list[str], n: int) -> list[Candidate]:
        data = await self.http.get_json(f"{S2}/paper/search", {
            "query": " ".join(kws), "limit": n,
            "fields": "title,abstract,year,externalIds,venue,citationCount,publicationTypes"}, timeout=8.0)
        out: list[Candidate] = []
        for p in (data or {}).get("data", []) or []:
            ext = p.get("externalIds") or {}
            doi = (ext.get("DOI") or "").lower() or None
            ident = doi or (f"arXiv:{ext['ArXiv']}" if ext.get("ArXiv") else str(p.get("paperId")))
            has_venue = bool(p.get("venue"))
            meta = SourceMetadata(
                tier="indexed_journal" if (doi and has_venue) else "preprint_or_thesis" if ext.get("ArXiv") else "official_technical_doc",
                peer_status="peer_reviewed" if (doi and has_venue) else "preprint", is_core_indexed=bool(doi and has_venue),
                citations=p.get("citationCount"), age_years=None, abstract_only=True)
            out.append(Candidate(
                locator=ident, content=f"{p.get('title') or ''}. {p.get('abstract') or ''}".strip(),
                origin_scope="external_source", metadata=meta, document_key=ident,
                extra={"access_level": "abstract_only", "title": p.get("title") or "", "canonical_id": ident}))
        return out

    async def _crossref(self, kws: list[str], n: int) -> list[Candidate]:
        params: dict[str, Any] = {"query": " ".join(kws), "rows": n,
                                  "select": "DOI,title,abstract,issued,type,container-title,is-referenced-by-count"}
        if contact_email():
            params["mailto"] = contact_email()
        data = await self.http.get_json(f"{CROSSREF}/works", params, timeout=8.0)
        out: list[Candidate] = []
        for it in ((data or {}).get("message") or {}).get("items", []) or []:
            title = (it.get("title") or [""])[0]
            abstract = re.sub(r"<[^>]+>", " ", it.get("abstract") or "")
            doi = (it.get("DOI") or "").lower()
            kind = it.get("type")
            meta = SourceMetadata(
                tier="indexed_journal" if kind == "journal-article" else "preprint_or_thesis" if kind == "posted-content"
                else "official_technical_doc",
                peer_status="peer_reviewed" if kind == "journal-article" else "preprint", is_core_indexed=bool(doi),
                citations=it.get("is-referenced-by-count"), abstract_only=True)
            out.append(Candidate(
                locator=doi, content=f"{title}. {abstract}".strip(), origin_scope="external_source", metadata=meta,
                document_key=doi, extra={"access_level": "abstract_only", "title": title, "canonical_id": doi}))
        return out


class WebSearchSource:
    """Brazo ``web_search`` (Tavily). Solo se crea si hay TAVILY_API_KEY; 8 resultados -> MMR 4 en el retriever."""

    def __init__(self, http: CachedHttp, api_key: str, source_id: str = "web_search", max_results: int = 8) -> None:
        self.http, self._key, self._source_id, self.max_results = http, api_key, source_id, max_results

    @classmethod
    def from_env(cls, http: CachedHttp) -> WebSearchSource | None:
        key = os.environ.get("TAVILY_API_KEY")
        return cls(http, key) if key else None

    @property
    def source_id(self) -> str:
        return self._source_id

    async def fetch_candidates(self, query: str, filters: dict[str, Any], top_k: int = 8) -> list[Candidate]:
        kws = filters.get("keywords") or extract_keywords(filters.get("keywords_text") or query)
        if not kws:
            return []
        data = await self.http.post_json(
            TAVILY, {"query": " ".join(kws), "max_results": min(top_k, self.max_results), "search_depth": "basic"},
            headers={"Authorization": f"Bearer {self._key}"}, timeout=10.0)
        out: list[Candidate] = []
        for r in (data or {}).get("results", []) or []:
            url = r.get("url") or ""
            base = url.split("?")[0].split("#")[0]
            out.append(Candidate(
                locator=url, content=f"{r.get('title') or ''}. {r.get('content') or ''}".strip(),
                origin_scope="external_source", document_key=base,
                metadata=SourceMetadata(tier="general_web", peer_status="no_review", abstract_only=False),
                extra={"title": r.get("title") or "", "access_level": "full_text"}))
        return out
