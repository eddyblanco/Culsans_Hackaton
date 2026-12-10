"""Niveles 1 y 2: existencia (anti citas fantasma) y retractacion. Pre-bucle, 100% de las referencias."""

from __future__ import annotations

import asyncio
import re

from culsans_research.adapters.sources.crossref_openalex import LookupUnavailable
from culsans_research.bibliography.gray import (
    PMID_RE,
    UrlCheck,
    UrlCheckerPort,
    extract_url,
    has_formal_metadata,
    has_gray_markers,
)
from culsans_research.domain.schemas import (
    CitationAuditRecord,
    ContradictionRecord,
    ReferenceEntry,
    SubQuestion,
)
from culsans_research.domain.state import ResearchRunState
from culsans_research.math_core.matching import (
    AUTO_RESOLVE,
    GHOST_BELOW,
    normalize_text,
    reference_match_score,
)
from culsans_research.ports.sources import BibliographicLookupPort, WorkMetadata
from culsans_research.tracing import TraceRecorder


def raw_text_match_score(ref: ReferenceEntry, w: WorkMetadata) -> float:
    """Similitud del trabajo candidato contra el texto COMPLETO de la referencia (caso titulo mal parseado o truncado):
    0.65 * cobertura de los tokens del titulo + 0.25 * apellido de algun autor + 0.10 * anio (+-1)."""
    raw = set(normalize_text(ref.raw_citation_text).split())
    toks = [t for t in normalize_text(w.title).split() if len(t) > 2]
    if not toks:
        return 0.0
    cover = sum(t in raw for t in toks) / len(toks)
    surnames = [normalize_text(a.split(",")[0]).split()[0] for a in w.authors if a.strip() and normalize_text(a.split(",")[0])]
    au = 1.0 if any(sn in raw for sn in surnames) else 0.0
    yr = 1.0 if w.year and any(str(y) in ref.raw_citation_text for y in (w.year - 1, w.year, w.year + 1)) else 0.0
    return 0.65 * cover + 0.25 * au + 0.10 * yr


_ARXIV_ID = re.compile(r"^arxiv:(\d{4}\.\d{4,5})$", re.IGNORECASE)


class ReferenceResolver:
    def __init__(self, tracer: TraceRecorder, lookup: BibliographicLookupPort, concurrency: int = 3,
                 url_checker: UrlCheckerPort | None = None, secondary: BibliographicLookupPort | None = None) -> None:
        self.tracer, self.lookup, self.url_checker, self.secondary = tracer, lookup, url_checker, secondary
        self._sem = asyncio.Semaphore(concurrency)

    def _score(self, ref: ReferenceEntry, w: WorkMetadata) -> float:
        return reference_match_score(ref.parsed_title, ref.parsed_authors, ref.parsed_year, w.title, w.authors, w.year)

    async def _by_id(self, ident: str) -> WorkMetadata | None:
        m = _ARXIV_ID.match(ident)
        if m:  # los arXiv tienen DOI de DataCite 10.48550/arXiv.<id>, indexado por OpenAlex
            return await self.lookup.by_identifier(f"10.48550/arXiv.{m.group(1)}")
        return await self.lookup.by_identifier(ident)

    async def _resolve_one(self, ref: ReferenceEntry) -> tuple[str, WorkMetadata | None, float, UrlCheck | None]:
        """Un fallo TRANSITORIO de red (tras los reintentos del adaptador) NO es una cita fantasma: ``lookup_failed``."""
        try:
            return await self._resolve_checked(ref)
        except LookupUnavailable:
            return "lookup_failed", None, 0.0, UrlCheck("unchecked", "no se pudo verificar por fallo de red")

    async def _resolve_checked(self, ref: ReferenceEntry) -> tuple[str, WorkMetadata | None, float, UrlCheck | None]:
        async with self._sem:
            doi_work: WorkMetadata | None = None
            if ref.parsed_doi_or_arxiv:
                w = await self._by_id(ref.parsed_doi_or_arxiv)
                doi_work = w
                if w is not None:
                    s = self._score(ref, w) if ref.parsed_title else 1.0
                    if s >= AUTO_RESOLVE or not ref.parsed_title:
                        return "resolved_exact", w, s, None
                    if s >= GHOST_BELOW:  # el DOI EXISTE y el titulo coincide razonablemente: se conserva ESA obra (con su integridad)
                        return "resolved_fuzzy", w, s, None
            first = ref.parsed_authors[0] if ref.parsed_authors else None
            cands = await self.lookup.search(ref.parsed_title or ref.raw_citation_text, first, ref.parsed_year)
            scored = sorted(((self._score(ref, w), w) for w in cands), key=lambda t: -t[0])
            best = scored[0][0] if scored else 0.0
            if best < AUTO_RESOLVE:
                # titulo ausente o truncado (p. ej. Chard et al.): consulta Crossref query.bibliographic con la
                # referencia COMPLETA antes de declarar S_match < 0.65
                extra = await self.lookup.search(ref.raw_citation_text, first, ref.parsed_year)
                rescored = sorted(((raw_text_match_score(ref, w), w) for w in [*cands, *extra]), key=lambda t: -t[0])
                if rescored and rescored[0][0] >= AUTO_RESOLVE and rescored[0][0] > best:
                    return "resolved_fuzzy", rescored[0][1], rescored[0][0], None
            sec_failed = False
            if best < AUTO_RESOLVE and self.secondary is not None:  # 3.a fuente (Semantic Scholar) antes de ambigua/fantasma
                found, sec_failed = await self._secondary_match(ref, first, doi_work)
                if found is not None:
                    return found
            if scored and best >= AUTO_RESOLVE:
                return "resolved_fuzzy", scored[0][1], best, None
            if scored and best >= GHOST_BELOW:
                return "ambiguous", scored[0][1], best, None
            if doi_work is not None:  # el DOI existe pero el titulo no coincide: ambigua, nunca fantasma
                return "ambiguous", doi_work, best, None
            res = await self._unmatched(ref, best)
            if sec_failed and res[0] == "unresolved_ghost":  # no se pudo consultar la 3.a fuente: no se acusa fantasma
                raise LookupUnavailable(ref.raw_citation_text[:60])
            return res

    async def _secondary_match(self, ref: ReferenceEntry, first: str | None, doi_work: WorkMetadata | None):
        """Semantic Scholar por DOI y por titulo. Devuelve ``(resultado | None, fallo_de_red)``."""
        from culsans_research.adapters.http import HttpUnavailable

        failed = False
        try:
            if ref.parsed_doi_or_arxiv and doi_work is None:
                w = await self.secondary.by_identifier(ref.parsed_doi_or_arxiv)  # type: ignore[union-attr]
                if w is not None:
                    s = self._score(ref, w) if ref.parsed_title else 1.0
                    return (("resolved_exact", w, s, None) if s >= AUTO_RESOLVE or not ref.parsed_title
                            else ("ambiguous", w, s, None)), False
            cands = await self.secondary.search(ref.parsed_title or ref.raw_citation_text, first, ref.parsed_year)  # type: ignore[union-attr]
            scored = sorted(((self._score(ref, w), w) for w in cands), key=lambda t: -t[0])
            if scored and scored[0][0] >= AUTO_RESOLVE:
                return ("resolved_fuzzy", scored[0][1], scored[0][0], None), False
            raw_scored = sorted(((raw_text_match_score(ref, w), w) for w in cands), key=lambda t: -t[0])
            if raw_scored and raw_scored[0][0] >= AUTO_RESOLVE:
                return ("resolved_fuzzy", raw_scored[0][1], raw_scored[0][0], None), False
        except (LookupUnavailable, HttpUnavailable):
            failed = True
        return None, failed

    async def _unmatched(self, ref: ReferenceEntry, best: float) -> tuple[str, None, float, UrlCheck | None]:
        """Sin registro en Crossref/OpenAlex/Semantic Scholar: literatura gris vs. cita fantasma."""
        raw = ref.raw_citation_text
        declared_doi = bool(ref.parsed_doi_or_arxiv)
        url = extract_url(raw)
        chk: UrlCheck | None = None
        if url and not declared_doi:
            chk = await self.url_checker.check(url) if self.url_checker else UrlCheck("unchecked", "sin verificador de URL")
            if chk.status in ("live", "archived"):
                return "unindexed_gray_literature", None, best, chk  # URL viva o archivada: existe; nunca degrada
        if has_formal_metadata(raw, declared_doi):
            return "unresolved_ghost", None, best, chk
        if url or has_gray_markers(raw):
            return "unverified_gray_source", None, best, chk
        return "ambiguous", None, best, chk

    async def audit(self, state: ResearchRunState) -> list[CitationAuditRecord]:
        refs = list(state.references.values())
        records: list[CitationAuditRecord] = []
        with self.tracer.span("bibliography", "resolve_references", "resolve", step=0,
                              caused_by=state.last_stage_event_id, inputs=[r.ref_id for r in refs]) as sp:
            results = await asyncio.gather(*[self._resolve_one(r) for r in refs])
            for ref, (status, work, score, chk) in zip(refs, results, strict=True):
                integrity = work.integrity if work else "unknown"
                pm = PMID_RE.search(ref.raw_citation_text)
                if pm and integrity != "retracted" and hasattr(self.lookup, "pubmed_integrity"):
                    pub = await self.lookup.pubmed_integrity(pm.group(1))  # type: ignore[attr-defined]
                    if pub == "retracted":
                        integrity = "retracted"
                        if work is not None:
                            work.retraction_details = "PubMed esummary: Retracted Publication"
                severity = {"unresolved_ghost": "critical", "unverified_gray_source": "medium",
                            "unindexed_gray_literature": "low", "lookup_failed": "low"}.get(status)
                rec = CitationAuditRecord(
                    run_id=state.run_id, ref_id=ref.ref_id,
                    linked_claim_ids=[c for c, rs in state.metadata.get("claim_refs", {}).items() if ref.ref_id in rs],
                    resolution_status=status,  # type: ignore[arg-type]
                    canonical_doi_or_id=work.canonical_id if work else None,
                    matched_metadata_similarity=min(1.0, max(0.0, score)),
                    integrity_status=integrity,  # type: ignore[arg-type]
                    retraction_details=work.retraction_details if work else None,
                    content_access_level="metadata_only" if work else "unavailable",
                    severity=severity, rationale=chk.detail if chk else None,  # type: ignore[arg-type]
                    created_by_event_id=sp.event_id,
                )
                state.citation_audits[rec.citation_audit_id] = rec
                records.append(rec)
                if status == "unresolved_ghost":
                    self._ghost(state, ref, rec, sp.event_id)
                elif integrity == "retracted":
                    self._retracted(state, ref, rec, sp.event_id)
            sp.set_outputs(*[r.citation_audit_id for r in records])
            sp.metric("lookup_failed", sum(r.resolution_status == "lookup_failed" for r in records))
            sp.metric("ghost", sum(r.resolution_status == "unresolved_ghost" for r in records))
            sp.metric("gray", sum(r.resolution_status in ("unindexed_gray_literature", "unverified_gray_source") for r in records))
            sp.metric("retracted", sum(r.integrity_status == "retracted" for r in records))
            sp.summarize(f"{len(records)} referencias auditadas (existencia + retractacion)")
        state.last_stage_event_id = self.tracer.last_event_id
        return records

    def _ghost(self, state: ResearchRunState, ref: ReferenceEntry, rec: CitationAuditRecord, ev: str) -> None:
        side_a = (ref.in_text_mention_segment_ids or [ref.ref_id])[0]
        c = ContradictionRecord(
            run_id=state.run_id, claim_id=(rec.linked_claim_ids or [None])[0], scope="external_conflict",
            severity="critical", side_a_ref=side_a, side_b_ref=ref.ref_id,
            description=f"Cita fantasma: no se pudo resolver {ref.raw_citation_text[:120]!r} en ninguna fuente bibliografica",
            created_by_event_id=ev,
        )
        state.contradictions[c.contradiction_id] = c

    def _retracted(self, state: ResearchRunState, ref: ReferenceEntry, rec: CitationAuditRecord, ev: str) -> None:
        used = bool(rec.linked_claim_ids or ref.in_text_mention_segment_ids)
        side_a = (ref.in_text_mention_segment_ids or [ref.ref_id])[0]
        c = ContradictionRecord(
            run_id=state.run_id, claim_id=(rec.linked_claim_ids or [None])[0], scope="external_conflict",
            severity="high" if used else "medium", side_a_ref=side_a, side_b_ref=ref.ref_id,
            description=f"Cita RETRACTADA {'usada en el texto' if used else 'en la bibliografia'}: {ref.raw_citation_text[:110]!r} "
                        f"({rec.retraction_details or 'retractada'})",
            created_by_event_id=ev)
        state.contradictions[c.contradiction_id] = c
        if not rec.linked_claim_ids:
            return
        q = SubQuestion(
            run_id=state.run_id, target_claim_ids=rec.linked_claim_ids, inquiry_kind="citation_verification", priority=1.0,
            question_text=f"El trabajo citado {ref.raw_citation_text[:100]!r} esta RETRACTADO: ¿el documento lo usa como evidencia valida o como ejemplo historico?",
            created_by_event_id=ev,
        )
        state.subquestions[q.question_id] = q
