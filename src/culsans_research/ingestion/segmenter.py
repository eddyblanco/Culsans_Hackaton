"""Segmentacion estructural para texto plano / Markdown (tablas, ecuaciones, referencias).

Los parsers de PDF/LaTeX/DOCX/HTML son adaptadores (``DocumentParserPort``) y quedan para una fase posterior.
No asume secciones fijas: si no hay encabezados, ``inferred_section`` queda en None.
"""

from __future__ import annotations

import re

from culsans_research.domain.schemas import DocumentSegment
from culsans_research.ingestion.chunker import chunk_prose, chunk_table

_SECTION_KEYS: list[tuple[str, tuple[str, ...]]] = [
    ("abstract", ("abstract", "resumen")),
    ("introduction", ("introduction", "introduccion", "introducción")),
    ("related_work", ("related work", "background", "trabajos relacionados", "estado del arte")),
    ("methods", ("method", "métod", "metod", "materials", "materiales")),
    ("results", ("result", "resultado", "experiment")),
    ("discussion", ("discussion", "discusión", "discusion", "conclusion", "conclusión")),
    ("limitations", ("limitation", "limitacion", "limitación")),
    ("references", ("reference", "bibliograf", "bibliograph", "referencias")),
    ("appendix", ("appendix", "apéndice", "apendice", "anexo")),
]
_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_REF_ITEM = re.compile(r"^\s*(\[\d+\]|\d+\.)\s+\S")


def infer_section(heading: str) -> str | None:
    h = heading.lower()
    for name, keys in _SECTION_KEYS:
        if any(k in h for k in keys):
            return name
    return None


def segment_text(document_id: str, text: str) -> list[DocumentSegment]:
    segments: list[DocumentSegment] = []
    heading_path: list[str] = []
    section: str | None = None
    buf: list[str] = []
    buf_start = 0
    pos = 0

    def flush(end: int) -> None:
        nonlocal buf
        body = "\n".join(buf).strip()
        if body:
            ctype = "prose"
            lines = [ln for ln in body.splitlines() if ln.strip()]
            if all(ln.lstrip().startswith("|") for ln in lines):
                ctype = "table"
            elif body.startswith("$$") or body.startswith("\\begin{equation}"):
                ctype = "equation"
            elif body.lower().startswith(("figure", "fig.", "figura")):
                ctype = "figure_caption"
            if section == "references":
                # una entrada por linea o por item numerado
                for ln in lines:
                    segments.append(_mk(document_id, len(segments), section, heading_path, "reference_entry", ln.strip(), buf_start, end))
            else:
                parts = chunk_table(body) if ctype == "table" else chunk_prose(body) if ctype == "prose" else [body]
                for part in parts:
                    segments.append(_mk(document_id, len(segments), section, heading_path, ctype, part, buf_start, end))
        buf = []

    for line in text.splitlines(keepends=True):
        stripped = line.rstrip("\n")
        m = _HEADING.match(stripped)
        if m:
            flush(pos)
            level = len(m.group(1))
            heading_path = heading_path[: level - 1] + [m.group(2)]
            section = infer_section(m.group(2)) or (section if level > 1 else None)
            buf_start = pos + len(line)
        elif not stripped.strip():
            flush(pos)
            buf_start = pos + len(line)
        else:
            if not buf:
                buf_start = pos
            buf.append(stripped)
        pos += len(line)
    flush(pos)
    return segments


def _mk(doc: str, idx: int, section, path, ctype, text, start, end) -> DocumentSegment:
    return DocumentSegment(
        document_id=doc, order_index=idx, inferred_section=section, heading_path=list(path),
        content_type=ctype, text=text, char_start=start, char_end=end, page_or_location=f"seg{idx}",
    )
