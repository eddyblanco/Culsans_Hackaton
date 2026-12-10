"""Informe de carga (v3.1.1): cuanto del documento se leyo realmente y cuantas referencias parecen bien formadas.

Si la cobertura de texto es < 90 % o mas del 20 % de las referencias son sospechosas, se advierte claramente y se baja
``structure_confidence`` (lo que dispara el segundo lector y, si persiste, limita la etiqueta global)."""

from __future__ import annotations

from typing import Any

from culsans_research.bibliography.extractor import parse_reference
from culsans_research.domain.schemas import DocumentSegment

MIN_TEXT_COVERAGE = 0.90
MAX_SUSPICIOUS_REFS = 0.20
MIN_REFS_FOR_CHECK = 5  # con menos referencias el porcentaje no es significativo
DEGRADED_STRUCTURE_CONFIDENCE = 0.44  # < 0.45: activa el segundo lector


def reference_is_well_formed(raw: str) -> bool:
    """Autor + anio + titulo (un DOI suelto no basta: suele ser la continuacion de otra entrada)."""
    p = parse_reference(raw)
    return bool(p["authors"] and p["year"] and p["title"])


def build_load_report(segments: list[DocumentSegment], stats: dict[str, Any] | None, source_chars: int) -> dict[str, Any]:
    stats = stats or {}
    refs = [s.text for s in segments if s.content_type == "reference_entry"]
    ok = sum(reference_is_well_formed(r) for r in refs)
    seg_chars = sum(len(s.text) for s in segments)
    raw_chars = stats.get("chars_raw")  # solo los lectores de PDF informan los caracteres extraidos; Markdown/txt: cobertura plena
    coverage = min(1.0, seg_chars / raw_chars) if raw_chars else 1.0
    pages = stats.get("pages")
    pages_text = stats.get("pages_with_text")
    pct_pages = (pages_text / pages) if pages else 1.0
    suspicious = (len(refs) - ok) / len(refs) if refs else 0.0
    warnings: list[str] = []
    if coverage < MIN_TEXT_COVERAGE:
        warnings.append(f"Cobertura de texto {coverage:.0%} < {MIN_TEXT_COVERAGE:.0%}: parte del documento no se leyo.")
    if pages and pct_pages < MIN_TEXT_COVERAGE:
        warnings.append(f"Solo {pages_text}/{pages} paginas con texto extraible.")
    if len(refs) >= MIN_REFS_FOR_CHECK and suspicious > MAX_SUSPICIOUS_REFS:
        warnings.append(f"{suspicious:.0%} de las referencias parecen mal formadas (> {MAX_SUSPICIOUS_REFS:.0%}): revise la extraccion.")
    if not refs and source_chars > 0:
        warnings.append("No se detecto la seccion de Referencias.")
    fig = stats.get("figures")
    if fig:
        warnings += fig.get("warnings", [])
    return {
        "figures": fig,
        "pages": pages, "words": stats.get("words_total"), "pct_pages_with_text": round(pct_pages, 3),
        "text_coverage": round(coverage, 3), "segments": len(segments),
        "segments_by_type": {t: sum(s.content_type == t for s in segments) for t in sorted({s.content_type for s in segments})},
        "references": len(refs), "references_well_formed": ok, "references_suspicious_fraction": round(suspicious, 3),
        "degraded": coverage < MIN_TEXT_COVERAGE or (pages is not None and pct_pages < MIN_TEXT_COVERAGE)
        or (len(refs) >= MIN_REFS_FOR_CHECK and suspicious > MAX_SUSPICIOUS_REFS),
        "warnings": warnings,
    }
