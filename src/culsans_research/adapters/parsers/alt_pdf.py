"""Segundos lectores de PDF (extras opcionales): PyMuPDF4LLM <-> Docling. Se usan solo si structure_confidence < 0.45."""

from __future__ import annotations

import asyncio
import os
import tempfile

from culsans_research.domain.schemas import DocumentSegment, RawDocumentInput
from culsans_research.ingestion.segmenter import segment_text


class _PdfMarkdownReader:
    name = "alt"

    def supports(self, raw_format: str, mime_type: str | None) -> bool:
        return raw_format == "pdf" or mime_type == "application/pdf"

    def _to_markdown(self, path: str) -> str:  # pragma: no cover - depende del extra
        raise NotImplementedError

    async def parse(self, raw_input: RawDocumentInput, payload: bytes | str) -> list[DocumentSegment]:
        data = payload if isinstance(payload, bytes) else payload.encode("latin-1")
        fd, path = tempfile.mkstemp(suffix=".pdf")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            md = await asyncio.to_thread(self._to_markdown, path)
        finally:
            os.unlink(path)
        return segment_text(raw_input.document_id, md)


class PyMuPDF4LLMParser(_PdfMarkdownReader):
    name = "pymupdf4llm"

    def _to_markdown(self, path: str) -> str:  # pragma: no cover
        import pymupdf4llm

        return pymupdf4llm.to_markdown(path)


class DoclingParser(_PdfMarkdownReader):
    name = "docling"

    def _to_markdown(self, path: str) -> str:  # pragma: no cover
        from docling.document_converter import DocumentConverter

        return DocumentConverter().convert(path).document.export_to_markdown()


def available_alt_readers() -> list[_PdfMarkdownReader]:
    """Lectores alternativos instalados (pip install -e .[readers]); los ausentes se omiten sin error."""
    import importlib.util as u

    out: list[_PdfMarkdownReader] = []
    if u.find_spec("pymupdf4llm") is not None:
        out.append(PyMuPDF4LLMParser())
    if u.find_spec("docling") is not None:
        out.append(DoclingParser())
    return out
