"""Cliente HTTP comun: httpx + tenacity (reintentos exponenciales), timeouts por llamada y cache SQLite.

El User-Agent es generico; el correo de contacto solo se anade si el usuario define CULSANS_CONTACT_EMAIL.
``HttpUnavailable`` indica caida del servicio (transporte, timeout, 429/5xx tras los reintentos); una respuesta 404
devuelve ``None`` (no es una caida)."""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any

import httpx
from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from culsans_research.adapters.cache import BibCache, query_key

RETRY_STATUS = {429, 500, 502, 503, 504}


class HttpUnavailable(RuntimeError):
    pass


def contact_email() -> str | None:
    return os.environ.get("CULSANS_CONTACT_EMAIL") or None


def user_agent() -> str:
    email = contact_email()
    return "culsans-research/0.2" + (f" (mailto:{email})" if email else "")


class CachedHttp:
    def __init__(self, client: httpx.AsyncClient | None = None, cache: BibCache | None = None, *,
                 timeout: float = 8.0, retries: int = 2, wait_base: float = 0.5) -> None:
        self._owns = client is None
        self.client = client or httpx.AsyncClient(headers={"User-Agent": user_agent()}, timeout=timeout,
                                                  follow_redirects=True)
        self.cache, self.timeout, self.retries, self.wait_base = cache, timeout, retries, wait_base

    async def aclose(self) -> None:
        if self._owns:
            await self.client.aclose()

    async def _request(self, method: str, url: str, params: dict[str, Any] | None, json_body: Any,
                       headers: dict[str, str] | None, timeout: float) -> httpx.Response | None:
        async def once() -> httpx.Response | None:
            try:
                r = await self.client.request(method, url, params=params, json=json_body, headers=headers, timeout=timeout)
            except (httpx.TransportError, httpx.TimeoutException) as e:
                raise HttpUnavailable(f"{type(e).__name__}: {url}") from e
            if r.status_code == 404:
                return None
            if r.status_code in RETRY_STATUS:
                ra = r.headers.get("retry-after", "")
                if r.status_code == 429 and ra.isdigit():  # respeta Retry-After (acotado) antes del backoff de tenacity
                    await asyncio.sleep(min(float(ra), 10.0))
                raise HttpUnavailable(f"HTTP {r.status_code}: {url}")
            if r.status_code >= 400:
                return None
            return r

        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(self.retries + 1), wait=wait_exponential(multiplier=self.wait_base, max=8),
            retry=retry_if_exception_type(HttpUnavailable), reraise=True,
        ):
            with attempt:
                return await once()
        return None  # pragma: no cover

    async def get_json(self, url: str, params: dict[str, Any] | None = None, *, timeout: float | None = None,
                       headers: dict[str, str] | None = None, cache: bool = True) -> Any | None:
        key = query_key("GET", url, params)
        if cache and self.cache is not None:
            hit = self.cache.get(key)
            if hit is not None:
                return json.loads(hit)
        r = await self._request("GET", url, params, None, headers, timeout or self.timeout)
        if r is None:
            return None
        data = r.json()
        if cache and self.cache is not None:
            self.cache.set(key, json.dumps(data).encode())
        return data

    async def post_json(self, url: str, body: Any, *, headers: dict[str, str] | None = None,
                        timeout: float | None = None) -> Any | None:
        r = await self._request("POST", url, None, body, headers, timeout or self.timeout)
        return None if r is None else r.json()

    async def get_bytes(self, url: str, params: dict[str, Any] | None = None, *, timeout: float | None = None,
                        max_bytes: int | None = None) -> bytes | None:
        r = await self._request("GET", url, params, None, None, timeout or self.timeout)
        if r is None:
            return None
        return r.content[:max_bytes] if max_bytes else r.content

    async def get_text(self, url: str, params: dict[str, Any] | None = None, *, timeout: float | None = None) -> str | None:
        r = await self._request("GET", url, params, None, None, timeout or self.timeout)
        return None if r is None else r.text
