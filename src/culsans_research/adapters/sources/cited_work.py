"""CitedWorkProviderPort real: cascada Unpaywall -> arXiv -> Europe PMC XML -> abstract (OpenAlex / Semantic Scholar).

Maximo 40000 caracteres / 15 paginas por trabajo, timeout 12 s, 1 reintento; si el texto completo falla cae al
abstract y marca ``abstract_only``. El texto se segmenta al vuelo y se devuelven hasta 15 pasajes (BM25 contra la
consulta); el retriever aplica despues MMR 4.
"""

from __future__ import annotations

import asyncio
import io
import re
import xml.etree.ElementTree as ET
from typing import Any

from culsans_research.adapters.http import CachedHttp, HttpUnavailable, contact_email
from culsans_research.adapters.sources.corpus import OPENALEX, S2, _clean_doi
from culsans_research.ingestion.chunker import chunk_prose
from culsans_research.math_core.credibility import openalex_abstract_text
from culsans_research.math_core.ranking import bm25_scores, tokenize
from culsans_research.ports.sources import CitedPassages

MAX_CHARS = 40_000
MAX_PAGES = 15
MAX_PASSAGES = 15
FULLTEXT_TIMEOUT = 12.0
_ARXIV_ID = re.compile(r"(?:arxiv[:.\s/]*|arxiv\.org/(?:abs|pdf)/)(\d{4}\.\d{4,5}|[a-z\-]+/\d{7})", re.IGNORECASE)
_DOI_ARXIV = re.compile(r"10\.48550/arxiv\.(\d{4}\.\d{4,5})", re.IGNORECASE)


def pdf_bytes_to_text(data: bytes, max_pages: int = MAX_PAGES, max_chars: int = MAX_CHARS) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:  # pragma: no cover
        return ""
    try:
        reader = PdfReader(io.BytesIO(data))
        parts: list[str] = []
        total = 0
        for page in reader.pages[:max_pages]:
            t = (page.extract_text() or "").strip()
            parts.append(t)
            total += len(t)
            if total >= max_chars:
                break
        return re.sub(r"[ \t]+", " ", "\n".join(parts))[:max_chars]
    except Exception:  # noqa: BLE001 - PDF corrupto: se trata como fallo del texto completo
        return ""


def jats_to_text(xml: str, max_chars: int = MAX_CHARS) -> str:
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return ""
    body = root.find(".//body")
    if body is None:
        return ""
    paras = ["".join(p.itertext()).strip() for p in body.iter("p")]
    return re.sub(r"\s+", " ", "\n\n".join(p for p in paras if p))[:max_chars]


class CascadeCitedWorkProvider:
    def __init__(self, http: CachedHttp | None = None, email: str | None = None) -> None:
        self.http = http or CachedHttp(timeout=FULLTEXT_TIMEOUT, retries=1)
        self.email = email or contact_email()

    async def _openalex(self, doi: str) -> dict[str, Any] | None:
        try:
            return await self.http.get_json(f"{OPENALEX}/works/doi:{doi}", timeout=8.0)
        except HttpUnavailable:
            return None

    async def _pdf_text(self, url: str) -> str:
        data = await self.http.get_bytes(url, timeout=FULLTEXT_TIMEOUT, max_bytes=15_000_000)
        # pypdf es sincrono: en el bucle de eventos bloquearia TODO (incluidos los plazos asyncio.wait_for), asi que se
        # analiza en un hilo; si tarda mas que el plazo de la referencia, el paso sigue sin esperarlo.
        return await asyncio.to_thread(pdf_bytes_to_text, data) if data else ""

    async def _unpaywall(self, doi: str, work: dict[str, Any] | None = None) -> str:
        if not self.email:  # Unpaywall exige un correo: sin CULSANS_CONTACT_EMAIL se omite
            return ""
        d = await self.http.get_json(f"https://api.unpaywall.org/v2/{doi}", {"email": self.email}, timeout=8.0)
        url = ((d or {}).get("best_oa_location") or {}).get("url_for_pdf")
        return await self._pdf_text(url) if url else ""

    async def _arxiv(self, doi: str, work: dict[str, Any] | None) -> str:
        m = _DOI_ARXIV.search(doi) or _ARXIV_ID.search(doi)
        aid = m.group(1) if m else None
        if aid is None and work:
            for loc in work.get("locations") or []:
                mm = _ARXIV_ID.search(str((loc or {}).get("landing_page_url") or "") + " " + str((loc or {}).get("pdf_url") or ""))
                if mm:
                    aid = mm.group(1)
                    break
        return await self._pdf_text(f"https://arxiv.org/pdf/{aid}") if aid else ""

    async def _europepmc(self, doi: str, work: dict[str, Any] | None) -> str:
        pmcid = ((work or {}).get("ids") or {}).get("pmcid")
        pmcid = pmcid.rsplit("/", 1)[-1] if pmcid else None
        if not pmcid:
            d = await self.http.get_json("https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                                         {"query": f'DOI:"{doi}"', "format": "json", "resultType": "lite"}, timeout=8.0)
            hits = ((d or {}).get("resultList") or {}).get("result") or []
            pmcid = next((h.get("pmcid") for h in hits if h.get("pmcid")), None)
        if not pmcid:
            return ""
        xml = await self.http.get_text(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML", timeout=FULLTEXT_TIMEOUT)
        return jats_to_text(xml) if xml else ""

    async def _abstract(self, doi: str, work: dict[str, Any] | None) -> str:
        text = openalex_abstract_text(work) if work else ""
        if text:
            return text
        try:
            d = await self.http.get_json(f"{S2}/paper/DOI:{doi}", {"fields": "abstract"}, timeout=8.0)
        except HttpUnavailable:
            return ""
        return (d or {}).get("abstract") or ""

    @staticmethod
    def _passages(text: str, query: str) -> list[str]:
        chunks = chunk_prose(text)
        if len(chunks) <= MAX_PASSAGES:
            return chunks
        sc = bm25_scores(tokenize(query), [tokenize(c) for c in chunks])
        order = sorted(range(len(chunks)), key=lambda i: (-sc[i], i))[:MAX_PASSAGES]
        return [chunks[i] for i in sorted(order)]

    async def passages_for(self, canonical_id: str, query: str, top_k: int = MAX_PASSAGES) -> CitedPassages:
        doi = _clean_doi(canonical_id) or canonical_id
        work = await self._openalex(doi) if doi.startswith("10.") else None
        for stage in (self._unpaywall, self._arxiv, self._europepmc):
            try:
                text = await stage(doi, work)
            except HttpUnavailable:
                continue  # tras el reintento del cliente, se pasa a la siguiente etapa y, al final, al abstract
            if len(text) > 500:
                return CitedPassages("full_text", self._passages(text, query)[:top_k])
        abstract = await self._abstract(doi, work)
        if abstract:
            return CitedPassages("abstract_only", [abstract])
        return CitedPassages("metadata_only" if work else "unavailable", [])
