"""BibliographicLookupPort real: Crossref primero, OpenAlex como respaldo (httpx async).

User-Agent generico; el correo de contacto es opcional (CULSANS_CONTACT_EMAIL) para el "polite pool".
Deteccion de retractaciones: Crossref ``update-to``/``relation`` y OpenAlex ``is_retracted``.
"""

from __future__ import annotations

import asyncio
import os
import re
from typing import Any

from culsans_research.ports.sources import CitedPassages, WorkMetadata

CROSSREF = "https://api.crossref.org"
OPENALEX = "https://api.openalex.org"
_DOI = re.compile(r"10\.\d{4,9}/\S+", re.IGNORECASE)


def _clean_doi(s: str) -> str:
    m = _DOI.search(s)
    return m.group(0).rstrip(".,;)") .lower() if m else s.strip()


def _year(msg: dict[str, Any]) -> int | None:
    for k in ("issued", "published-print", "published-online", "created"):
        parts = (msg.get(k) or {}).get("date-parts") or [[None]]
        if parts and parts[0] and parts[0][0]:
            return int(parts[0][0])
    return None


def _crossref_work(m: dict[str, Any]) -> WorkMetadata:
    integrity, details = "clean", None
    for u in m.get("update-to", []) or []:
        t = (u.get("type") or "").lower()
        if t in ("retraction", "withdrawal"):
            integrity, details = "retracted", f"Crossref update-to: {t}"
        elif t == "expression_of_concern" and integrity == "clean":
            integrity, details = "expression_of_concern", "Crossref: expresion de preocupacion"
    for u in m.get("updated-by", []) or []:  # Retraction Watch -> Crossref: la OBRA ORIGINAL lista sus retractaciones
        t = (u.get("type") or "").lower()
        if t in ("retraction", "withdrawal"):
            integrity, details = "retracted", f"Crossref updated-by ({u.get('source', 'crossref')}): {t} {u.get('DOI', '')}".strip()
        elif t in ("expression_of_concern", "expression-of-concern") and integrity == "clean":
            integrity, details = "expression_of_concern", "Crossref: expresion de preocupacion"
    for u in (m.get("relation") or {}).get("is-retracted-by", []) or []:
        integrity, details = "retracted", f"Retractada por {u.get('id')}"
    title = (m.get("title") or [""])[0]
    authors = [f"{a.get('family', '')}, {a.get('given', '')}".strip(", ") for a in m.get("author", []) or []]
    return WorkMetadata(canonical_id=(m.get("DOI") or "").lower(), title=title, authors=authors,
                        year=_year(m), integrity=integrity, retraction_details=details)


def _openalex_work(w: dict[str, Any]) -> WorkMetadata:
    doi = _clean_doi(w.get("doi") or "") if w.get("doi") else (w.get("id") or "")
    authors = [(a.get("author") or {}).get("display_name", "") for a in w.get("authorships", []) or []]
    retracted = bool(w.get("is_retracted"))
    return WorkMetadata(canonical_id=doi, title=w.get("title") or w.get("display_name") or "", authors=authors,
                        year=w.get("publication_year"), integrity="retracted" if retracted else "clean",
                        retraction_details="OpenAlex is_retracted=true" if retracted else None)


def openalex_abstract(w: dict[str, Any]) -> str:
    inv = w.get("abstract_inverted_index") or {}
    pos = sorted((i, word) for word, idxs in inv.items() for i in idxs)
    return " ".join(word for _, word in pos)


class LookupUnavailable(RuntimeError):
    """Error TRANSITORIO (timeout, conexion, 429, 5xx) tras los reintentos: NO equivale a 'no encontrado'."""


class CrossrefOpenAlexLookup:
    def __init__(self, client=None, *, contact_email: str | None = None, retries: int = 3,
                 backoff: float = 0.5, timeout: float = 15.0) -> None:
        import httpx

        email = contact_email or os.environ.get("CULSANS_CONTACT_EMAIL")
        ua = "culsans-research/0.1" + (f" (mailto:{email})" if email else "")
        self._email = email
        self._client = client or httpx.AsyncClient(headers={"User-Agent": ua}, timeout=timeout)
        self.retries, self.backoff = retries, backoff

    async def _get(self, url: str, params: dict[str, Any] | None = None, strict: bool = False) -> dict[str, Any] | None:
        import httpx

        params = dict(params or {})
        if "api.openalex.org" in url:
            if self._email:
                params["mailto"] = self._email
            if os.environ.get("OPENALEX_API_KEY"):  # OpenAlex exige clave cuando se agota el presupuesto diario gratuito por IP
                params["api_key"] = os.environ["OPENALEX_API_KEY"]
        for attempt in range(self.retries):
            try:
                r = await self._client.get(url, params=params)
            except (httpx.TransportError, httpx.TimeoutException):
                r = None
            if r is not None:
                if r.status_code == 404:
                    return None
                if r.status_code < 400:
                    return r.json()
                if r.status_code not in (429, 500, 502, 503, 504):
                    return None
                ra = r.headers.get("retry-after", "")
                if ra.isdigit():  # respeta Retry-After (acotado)
                    await asyncio.sleep(min(float(ra), 10.0))
                    continue
            await asyncio.sleep(self.backoff * (2**attempt))
        if strict:  # reintentos agotados por error transitorio: se distingue de 404/respuesta vacia
            raise LookupUnavailable(url)
        return None

    async def by_identifier(self, doi_or_id: str) -> WorkMetadata | None:
        """``None`` solo si Crossref y OpenAlex responden que NO existe; ``LookupUnavailable`` si no se pudo comprobar."""
        doi = _clean_doi(doi_or_id)
        if not _DOI.match(doi):
            return None
        failed = False
        try:
            data = await self._get(f"{CROSSREF}/works/{doi}", strict=True)
        except LookupUnavailable:
            data, failed = None, True
        if data and data.get("message"):
            w = _crossref_work(data["message"])
            try:
                oa = await self._get(f"{OPENALEX}/works/doi:{doi}", strict=True)
            except LookupUnavailable:
                if w.integrity == "clean":  # NO se afirma 'clean' sin haber podido comprobar la retractacion
                    w.integrity, w.retraction_details = "unknown", "retractacion no comprobada: OpenAlex no disponible"
                return w
            if oa and oa.get("is_retracted") and w.integrity == "clean":
                w.integrity, w.retraction_details = "retracted", "OpenAlex is_retracted=true"
            return w
        try:
            oa = await self._get(f"{OPENALEX}/works/doi:{doi}", strict=True)
        except LookupUnavailable:
            oa, failed = None, True
        if oa:
            return _openalex_work(oa)
        if failed:
            raise LookupUnavailable(doi)
        return None

    async def pubmed_integrity(self, pmid: str) -> str:
        """PubMed esummary: ``pubtype`` con 'Retracted Publication' => retracted (solo si hay PMID)."""
        d = await self._get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
                            {"db": "pubmed", "id": pmid, "retmode": "json"})
        rec = ((d or {}).get("result") or {}).get(pmid) or {}
        types = [str(t).lower() for t in rec.get("pubtype") or []]
        return "retracted" if any("retracted publication" in t for t in types) else "clean"

    async def search(self, title: str, first_author: str | None, year: int | None) -> list[WorkMetadata]:
        params: dict[str, Any] = {"query.bibliographic": title, "rows": 5}
        if first_author:
            params["query.author"] = first_author
        failed = False
        try:
            data = await self._get(f"{CROSSREF}/works", params, strict=True)
        except LookupUnavailable:
            data, failed = None, True
        items = ((data or {}).get("message") or {}).get("items") or []
        if items:
            return [_crossref_work(i) for i in items]
        try:
            oa = await self._get(f"{OPENALEX}/works", {"search": title, "per-page": 5}, strict=True)
        except LookupUnavailable:
            oa, failed = None, True
        results = [_openalex_work(w) for w in (oa or {}).get("results", [])]
        if not results and failed:
            raise LookupUnavailable(title[:60])
        return results


class OpenAlexAbstractProvider:
    """CitedWorkProviderPort sencillo: solo el abstract (acceso 'abstract_only'); sin texto completo."""

    def __init__(self, lookup: CrossrefOpenAlexLookup) -> None:
        self._lookup = lookup

    async def passages_for(self, canonical_id: str, query: str, top_k: int = 3) -> CitedPassages:
        doi = _clean_doi(canonical_id)
        w = await self._lookup._get(f"{OPENALEX}/works/doi:{doi}") if _DOI.match(doi) else None
        text = openalex_abstract(w) if w else ""
        if text:
            return CitedPassages("abstract_only", [text])
        return CitedPassages("metadata_only" if w else "unavailable", [])
