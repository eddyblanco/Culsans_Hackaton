"""credibility_score 100% observable y determinista (Arquitectura v3.1 §11.6), sin LLM.

C(e) = clip[0.05, 0.99]( M_retr * M_pred * (0.35 S_tier + 0.25 S_peer + 0.20 S_impact + 0.20 S_evid) )
Todo sale de campos publicos de OpenAlex/Crossref o del segmento. Un retractado fuerza C = 0.0 (veto).
Segmentos internos: M_retr=M_pred=1, S_tier=0.75, S_peer=0.75, S_impact=0.50, S_evid=0.75 => C = 0.700 (MVP; v3.1 usaba 0.660).
Relevancia (fuera de este modulo): rho_i = clip[0,1]((cos(v_c, v_ei) - 0.20) / 0.55).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

SourceTier = Literal[
    "top_venue", "indexed_journal", "preprint_or_thesis", "official_technical_doc", "gray_verified",
    "general_web", "internal_document",
]
PeerStatus = Literal[
    "peer_reviewed_open", "peer_reviewed", "preprint_open", "preprint", "no_review"
]
EvidenceLevel = Literal["strong", "controlled", "observational", "opinion"]
Integrity = Literal["clean", "retracted", "expression_of_concern"]

TIER_SCORE: dict[str, float] = {
    "top_venue": 0.90, "indexed_journal": 0.75, "preprint_or_thesis": 0.55, "official_technical_doc": 0.45,
    "gray_verified": 0.35, "general_web": 0.20,
}
# Vector interno (origin_scope == "internal_document"); aplica a internal_consistency, data_check, method_rigor y conceptual
# MVP (9 dic): 0.70/0.75/0.50/0.75 => C = 0.700 (antes 0.660). Es el peso que limita llegar a "supported"; ajustable aqui.
INTERNAL_VECTOR = {"tier": 0.75, "peer": 0.75, "impact": 0.50, "evid": 0.75}
PEER_SCORE = {
    "peer_reviewed_open": 1.00, "peer_reviewed": 0.80, "preprint_open": 0.55,
    "preprint": 0.35, "no_review": 0.15,
}
# strong = revision sistematica/meta-analisis; controlled = marcadores empiricos; observational = defecto; opinion = editorial
EVID_SCORE = {"strong": 0.95, "controlled": 0.80, "observational": 0.65, "opinion": 0.30}
RETR_MULT = {"clean": 1.0, "expression_of_concern": 0.35, "retracted": 0.0}
PARTIAL_ACCESS_PENALTY = 0.70
FLOOR, CEIL = 0.05, 0.99


@dataclass(frozen=True)
class SourceMetadata:
    tier: SourceTier = "general_web"
    peer_status: PeerStatus = "no_review"
    evidence_level: EvidenceLevel = "observational"
    integrity: Integrity = "clean"
    is_core_indexed: bool = False  # DOAJ / Scopus / PubMed / OpenAlex verificado
    fwci: float | None = None
    citations: int | None = None
    age_years: float | None = None
    abstract_only: bool = False
    has_open_artifact: bool = False
    inquiry_kind: str | None = None  # informativo: el vector interno es el mismo para todas las indagaciones


def impact_score(fwci: float | None, citations: int | None, age_years: float | None) -> float:
    if age_years is not None and age_years < 1.0:
        return 0.50
    if fwci is not None:
        return min(1.0, max(0.1, math.log1p(max(0.0, fwci)) / math.log1p(5.0)))
    if citations is not None:
        years = max(1.0, age_years or 1.0)
        return min(1.0, max(0.0, math.log1p(citations / years) / math.log(50.0)))
    return 0.50  # SUPUESTO: sin datos de impacto -> neutral


def credibility_score(meta: SourceMetadata) -> float:
    m_retr = RETR_MULT[meta.integrity]
    if m_retr == 0.0:
        return 0.0  # veto duro
    if meta.tier == "internal_document":
        s_tier, s_peer, s_impact, s_evid = (INTERNAL_VECTOR[k] for k in ("tier", "peer", "impact", "evid"))
        m_pred = 1.0
    else:
        s_tier = TIER_SCORE[meta.tier]
        s_peer = PEER_SCORE[meta.peer_status]
        s_impact = impact_score(meta.fwci, meta.citations, meta.age_years)
        s_evid = EVID_SCORE[meta.evidence_level]
        m_pred = 1.0 if meta.is_core_indexed else 0.50
    if meta.abstract_only:
        s_evid *= PARTIAL_ACCESS_PENALTY
    raw = m_retr * m_pred * (0.35 * s_tier + 0.25 * s_peer + 0.20 * s_impact + 0.20 * s_evid)
    return min(CEIL, max(FLOOR, raw))


# ---------------------------------------------------------------- metadatos observables (OpenAlex)
_ARTIFACT = re.compile(
    r"github\.com|gitlab\.com|zenodo\.org|figshare\.com|osf\.io|datadryad|dryad\.|huggingface\.co|clinicaltrials\.gov", re.IGNORECASE)
_EMPIRICAL = ("randomized", "randomised", "controlled trial", "ablation", "benchmark", "empirical evaluation", "replication")
_PREPRINT_HOSTS = ("arxiv", "biorxiv", "medrxiv", "ssrn", "preprints", "researchsquare", "chemrxiv", "osf preprints")


def openalex_abstract_text(w: dict[str, Any]) -> str:
    inv = w.get("abstract_inverted_index") or {}
    pos = sorted((i, word) for word, idxs in inv.items() for i in idxs)
    return " ".join(word for _, word in pos)


def source_metadata_from_openalex(w: dict[str, Any], abstract_only: bool = True) -> SourceMetadata:
    """Deriva el SourceMetadata de un objeto /works de OpenAlex usando solo campos publicos."""
    loc = w.get("primary_location") or {}
    src = loc.get("source") or {}
    stype = (src.get("type") or "").lower()
    wtype = (w.get("type") or "").lower()
    title = (w.get("title") or w.get("display_name") or "")
    tl = title.lower()
    abstract = openalex_abstract_text(w).lower()
    stats = src.get("summary_stats") or {}
    in_doaj, is_core = bool(src.get("is_in_doaj")), bool(src.get("is_core"))
    issn = bool(src.get("issn_l") or src.get("issn"))
    has_doi = bool(w.get("doi"))
    host = ((src.get("display_name") or "") + " " + (loc.get("landing_page_url") or "")).lower()
    venue = stype in ("journal", "conference")
    high_impact = (stats.get("2yr_mean_citedness") or 0) >= 2.5 or (stats.get("h_index") or 0) >= 50

    if venue and (in_doaj or is_core) and high_impact:
        tier = "top_venue"
    elif wtype in ("preprint", "dissertation", "thesis") or any(h in host for h in _PREPRINT_HOSTS):
        tier = "preprint_or_thesis"
    elif venue and wtype in ("article", "review", "") and (issn or has_doi) or wtype in ("article", "review") and has_doi:
        tier = "indexed_journal"
    elif wtype in ("dataset", "software", "standard", "report", "peer-review", "book", "book-chapter") and has_doi:
        tier = "official_technical_doc"
    elif not has_doi:
        tier = "general_web"
    else:
        tier = "official_technical_doc"

    urls = " ".join(str(x.get("landing_page_url") or "") + " " + str(x.get("pdf_url") or "")
                    for x in (w.get("locations") or []) if isinstance(x, dict))
    artifact = bool(_ARTIFACT.search(urls + " " + abstract))
    if tier in ("top_venue", "indexed_journal"):
        peer = "peer_reviewed_open" if artifact else "peer_reviewed"
    elif tier == "preprint_or_thesis":
        peer = "preprint_open" if artifact else "preprint"
    else:
        peer = "no_review"

    if wtype in ("editorial", "letter", "erratum") or tl.startswith(("comment on", "opinion")):
        evid = "opinion"
    elif wtype == "review" or "systematic review" in tl or "meta-analysis" in tl:
        evid = "strong"
    elif any(m in tl or m in abstract for m in _EMPIRICAL):
        evid = "controlled"
    else:
        evid = "observational"

    year = w.get("publication_year")
    return SourceMetadata(
        tier=tier, peer_status=peer, evidence_level=evid,  # type: ignore[arg-type]
        integrity="retracted" if w.get("is_retracted") else "clean",
        is_core_indexed=bool(is_core or in_doaj or issn), fwci=w.get("fwci"), citations=w.get("cited_by_count"),
        age_years=(datetime.now(UTC).year - year) if isinstance(year, int) else None, abstract_only=abstract_only,
        has_open_artifact=artifact,
    )
