"""Literatura gris (v3.1 §11.5): clasificacion de referencias sin DOI/registro y verificador de URL + Wayback Machine.

* ``unindexed_gray_literature``: sin DOI ni registro en Crossref/OpenAlex, con marcadores de literatura gris y URL
  HTTP 200 (o captura en Wayback). Severidad low, NO genera ContradictionRecord.
* ``unverified_gray_source``: mismos marcadores pero la URL no responde y no hay archivo. Severidad medium; se informa,
  no es fantasma.
* ``unresolved_ghost``: SOLO si declara metadatos formales de revista/congreso indexado (journal/proceedings,
  volumen/paginas o DOI invalido) y no existe en ninguna base.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, Protocol

from culsans_research.adapters.http import CachedHttp, HttpUnavailable

URL_RE = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
GRAY_RE = re.compile(
    r"https?://|www\.|\bavailable (?:at|from|online)\b|\burl\b|\bstandard\b|\biso(?:/iec)?\s*\d|\bieee std\b|\brfc\s*\d+"
    r"|\bbadging\b|\bbulletin\b|\bnewsletter\b|\bworkshop\b|\btechnical report\b|\btech\.?\s*rep|\bwhite ?paper\b"
    r"|\bsoftware\b|\brepository\b|\bgithub\b|\bgitlab\b|\bdataset\b|\bmanual\b|\bdocumentation\b|\bblog\b|\bpreprint\b",
    re.IGNORECASE)
FORMAL_RE = re.compile(
    r"\bjournal of\b|\bjournal\b|\bproceedings\b|\bproc\.|\bconference on\b|\btransactions\b|\btrans\.|\bvol\.?\s*\d"
    r"|\bpp\.?\s*\d|\b\d{1,4}\s*\(\d{1,3}\)\s*[:,]|\bsymposium on\b|\bletters\b", re.IGNORECASE)
PMID_RE = re.compile(r"\bPMID[:\s]*(\d{5,9})\b", re.IGNORECASE)

UrlStatus = Literal["live", "archived", "dead", "unchecked"]


def extract_url(raw: str) -> str | None:
    m = URL_RE.search(raw)
    return m.group(0).rstrip(".,;)]}") if m else None


def has_formal_metadata(raw: str, declared_doi: bool) -> bool:
    return declared_doi or bool(FORMAL_RE.search(raw))


def has_gray_markers(raw: str) -> bool:
    return bool(GRAY_RE.search(raw))


@dataclass(frozen=True)
class UrlCheck:
    status: UrlStatus
    detail: str = ""


class UrlCheckerPort(Protocol):
    async def check(self, url: str) -> UrlCheck: ...


class HttpUrlChecker:
    """HEAD/GET (HTTP 200 => live) y, si falla, API de disponibilidad de Wayback Machine. Con timeouts y cache."""

    def __init__(self, http: CachedHttp, timeout: float = 8.0) -> None:
        self.http, self.timeout = http, timeout

    async def _alive(self, url: str) -> bool:
        import httpx

        for method in ("HEAD", "GET"):
            try:
                r = await self.http.client.request(method, url, timeout=self.timeout, follow_redirects=True)
            except (httpx.TransportError, httpx.TimeoutException):
                continue
            if r.status_code == 200:
                return True
            if method == "HEAD" and r.status_code in (403, 405, 501):
                continue
            if r.status_code < 400:
                return True
        return False

    async def check(self, url: str) -> UrlCheck:
        if await self._alive(url):
            return UrlCheck("live", "HTTP 200")
        try:
            d = await self.http.get_json("https://archive.org/wayback/available", {"url": url}, timeout=self.timeout)
        except HttpUnavailable:
            return UrlCheck("dead", "URL sin respuesta; Wayback no disponible")
        snap = ((d or {}).get("archived_snapshots") or {}).get("closest") or {}
        if snap.get("available"):
            return UrlCheck("archived", f"Wayback: {snap.get('url', '')}")
        return UrlCheck("dead", "URL sin respuesta y sin captura en Wayback Machine")
