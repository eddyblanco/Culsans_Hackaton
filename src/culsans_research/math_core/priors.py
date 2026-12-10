"""Matriz de priors Beta(a0, b0) por inquiry_kind x fuente (v3.1 A2). ``None`` = PROHIBIDO.

Una fuente prohibida se excluye de ``available_sources`` para ese tipo de indagacion: la anti-circularidad
(p. ej. validar la literatura con el propio documento) se garantiza por construccion, no por penalizacion.
"""

from __future__ import annotations

from collections.abc import Iterable

P = tuple[float, float] | None

INQUIRY_SOURCE_PRIORS: dict[str, dict[str, P]] = {
    "internal_consistency": {
        "document_segments": (5, 1), "dataset_tables": (3, 2), "cited_work_fulltext": None,
        "academic_corpus": None, "web_search": None,
    },
    "data_check": {
        "document_segments": (2, 2), "dataset_tables": (5, 1), "cited_work_fulltext": None,
        "academic_corpus": None, "web_search": None,
    },
    "method_rigor": {
        "document_segments": (3, 2), "dataset_tables": (2, 2), "cited_work_fulltext": None,
        "academic_corpus": (4, 1), "web_search": (2, 3),
    },
    "literature_validation": {
        "document_segments": None, "dataset_tables": None, "cited_work_fulltext": (2, 2),
        "academic_corpus": (5, 1), "web_search": (2, 2),
    },
    "conceptual": {
        "document_segments": (2, 3), "dataset_tables": None, "cited_work_fulltext": (2, 2),
        "academic_corpus": (4, 1), "web_search": (2, 2),
    },
    "citation_verification": {  # solo el texto de la obra citada: academic_corpus/web_search desperdiciaban pasos sin leer la cita
        "document_segments": None, "dataset_tables": None, "cited_work_fulltext": (6, 1),
        "academic_corpus": None, "web_search": None,
    },
}

# Orden de preferencia estable para desempates/listados
SOURCE_ORDER = ["document_segments", "dataset_tables", "cited_work_fulltext", "academic_corpus", "web_search"]


def allowed_sources(kind: str, available: Iterable[str]) -> list[str]:
    row = INQUIRY_SOURCE_PRIORS[kind]
    avail = set(available)
    return [s for s in SOURCE_ORDER if s in avail and row.get(s) is not None]


def bandit_priors() -> dict[tuple[str, str], tuple[float, float]]:
    return {(k, s): (float(p[0]), float(p[1])) for k, row in INQUIRY_SOURCE_PRIORS.items()
            for s, p in row.items() if p is not None}
