"""Router de formatos. Hoy: markdown/txt nativos; el resto requiere un DocumentParserPort registrado."""

from __future__ import annotations

import hashlib

from culsans_research.domain.schemas import DocumentSegment, RawDocumentInput
from culsans_research.ingestion.segmenter import segment_text
from culsans_research.ports.parsers import DocumentParserPort


class UnsupportedFormatError(ValueError):
    pass


class FormatRegistry:
    def __init__(self, parsers: list[DocumentParserPort] | None = None) -> None:
        self.parsers = list(parsers or [])
        self.last_parse_stats: dict = {}

    @staticmethod
    def build_input(run_id: str, filename: str, raw_format: str, payload: bytes | str) -> RawDocumentInput:
        data = payload if isinstance(payload, bytes) else payload.encode("utf-8")
        return RawDocumentInput(
            run_id=run_id, source_uri_or_filename=filename, raw_format=raw_format,  # type: ignore[arg-type]
            content_hash=hashlib.sha256(data).hexdigest(),
        )

    async def parse(self, raw: RawDocumentInput, payload: bytes | str) -> list[DocumentSegment]:
        for p in self.parsers:
            if p.supports(raw.raw_format, raw.mime_type):
                segs = await p.parse(raw, payload)
                self.last_parse_stats = dict(getattr(p, "last_stats", {}) or {})
                return segs
        if raw.raw_format in ("markdown", "txt"):
            text = payload.decode("utf-8") if isinstance(payload, bytes) else payload
            return segment_text(raw.document_id, text)
        raise UnsupportedFormatError(f"sin parser para el formato {raw.raw_format!r}")
