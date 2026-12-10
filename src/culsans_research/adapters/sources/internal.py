"""Brazos locales: ``document_segments`` (solo prosa) y ``dataset_tables`` (segmentos no prosaicos + extractor numerico)."""

from __future__ import annotations

import re
from typing import Any

from culsans_research.domain.schemas import DocumentSegment
from culsans_research.math_core.credibility import SourceMetadata
from culsans_research.math_core.ranking import bm25_scores, tokenize
from culsans_research.ports.sources import Candidate

NON_PROSE = ("table", "equation", "figure_caption", "code_or_data")
_NUM = re.compile(r"(?<![\w.])[-+]?\d+(?:[.,]\d+)?\s?%?")
_KV = re.compile(r"\b([A-Za-z][A-Za-z_ ]{0,24}?)\s*[=:]\s*([-+]?\d+(?:[.,]\d+)?\s?%?)")


def extract_numbers(text: str) -> dict[str, list[str]]:
    """Extractor numerico por expresiones regulares: pares ``etiqueta = valor`` y la lista de cifras sueltas."""
    pairs = [f"{k.strip()}={v.strip()}" for k, v in _KV.findall(text)]
    nums = [n.strip() for n in _NUM.findall(text)]
    return {"pairs": pairs, "numbers": nums}


def has_tables(segments: list[DocumentSegment]) -> bool:
    return any(s.content_type in NON_PROSE for s in segments)


class _LocalSource:
    types: tuple[str, ...] = ()

    def __init__(self, segments: list[DocumentSegment], source_id: str) -> None:
        self._segments = [s for s in segments if s.content_type in self.types]
        self._source_id = source_id

    @property
    def source_id(self) -> str:
        return self._source_id

    def _content(self, s: DocumentSegment) -> str:
        return s.text

    async def fetch_candidates(self, query: str, filters: dict[str, Any], top_k: int = 30) -> list[Candidate]:
        docs = [tokenize(s.text) for s in self._segments]
        scores = bm25_scores(tokenize(query), docs)
        exclude = set(filters.get("exclude_segment_ids", []))
        order = sorted(range(len(self._segments)), key=lambda i: (-scores[i], i))
        out: list[Candidate] = []
        for i in order:  # se incluyen tambien los de score 0: la busqueda densa puede rescatarlos
            s = self._segments[i]
            if s.segment_id in exclude:
                continue
            out.append(Candidate(
                locator=s.segment_id, content=self._content(s), origin_scope="internal_document",
                supporting_segment_ids=[s.segment_id], document_key="internal_document",
                metadata=SourceMetadata(tier="internal_document", inquiry_kind=filters.get("inquiry_kind")),
            ))
            if len(out) >= top_k:
                break
        return out


class InternalSegmentSource(_LocalSource):
    """Brazo ``document_segments``: solo ``content_type == "prose"``."""

    types = ("prose",)

    def __init__(self, segments: list[DocumentSegment], source_id: str = "document_segments") -> None:
        super().__init__(segments, source_id)


class DatasetTableSource(_LocalSource):
    """Brazo ``dataset_tables``: tablas, ecuaciones, pies de figura y codigo/datos, con cifras extraidas por regex."""

    types = NON_PROSE

    def __init__(self, segments: list[DocumentSegment], source_id: str = "dataset_tables") -> None:
        super().__init__(segments, source_id)

    def _content(self, s: DocumentSegment) -> str:
        ex = extract_numbers(s.text)
        extra = ""
        if ex["pairs"] or ex["numbers"]:
            extra = "\n[Valores numericos extraidos] " + "; ".join(ex["pairs"][:20] or ex["numbers"][:30])
        return s.text + extra
