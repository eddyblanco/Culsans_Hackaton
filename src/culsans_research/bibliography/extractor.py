"""ReferenceExtractor (heuristico determinista) + CitationContextLinker.

El parser LLM de respaldo (DOCX/texto libre) y GROBID/BibTeX quedan como adaptadores futuros.
"""

from __future__ import annotations

import re

from culsans_research.bibliography.refparse import (
    dehyphenate,
    hyphen_vocabulary,
    parse_reference,
    surname_of,
)
from culsans_research.domain.schemas import ReferenceEntry
from culsans_research.domain.state import ResearchRunState
from culsans_research.tracing import TraceRecorder

__all__ = ["CitationContextLinker", "ReferenceExtractor", "parse_reference"]


class ReferenceExtractor:
    def __init__(self, tracer: TraceRecorder) -> None:
        self.tracer = tracer

    def extract(self, state: ResearchRunState) -> list[ReferenceEntry]:
        assert state.document is not None
        entries: list[ReferenceEntry] = []
        with self.tracer.span("bibliography", "extract_references", "transform", step=0,
                              caused_by=state.last_stage_event_id) as sp:
            # vocabulario del propio documento (cuerpo + referencias) para des-guionar los cortes de linea de las referencias
            vocab = hyphen_vocabulary(s.text for s in state.segments.values())
            for seg in sorted(state.segments.values(), key=lambda s: s.order_index):
                if seg.content_type != "reference_entry":
                    continue
                raw_text = dehyphenate(seg.text, vocab)
                p = parse_reference(raw_text, vocab)
                markers = [p["marker"]] if p["marker"] else []
                if p["authors"] and p["year"]:
                    markers.append(f"{surname_of(p['authors'][0])} et al., {p['year']}")
                ref = ReferenceEntry(
                    document_id=state.document.document_id, run_id=state.run_id, raw_citation_text=raw_text,
                    citation_markers=markers, parsed_title=p["title"], parsed_authors=p["authors"],
                    parsed_year=p["year"], parsed_doi_or_arxiv=p["doi"], created_by_event_id=sp.event_id,
                )
                state.references[ref.ref_id] = ref
                entries.append(ref)
            sp.set_outputs(*[r.ref_id for r in entries])
            sp.metric("n_references", len(entries))
            sp.summarize(f"{len(entries)} referencias extraidas")
        state.last_stage_event_id = self.tracer.last_event_id
        return entries


# Enlace cita-afirmacion en dos fases (v3.1): (1) regex numerico y autor-anio dentro de +-1 oracion del
# verbatim_anchor; (2) respaldo con los cited_ref_markers que el LLM devolvio en el prompt.
NUM_CITE = re.compile(r"\[(\d+(?:[,\-–]\d+)*)\]")
AUTHOR_YEAR = re.compile(r"\(([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(?:\s+et\s+al\.)?,?\s+\d{4}[a-z]?)\)")
NARRATIVE_AY = re.compile(r"([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)(?:\s+et\s+al\.)?\s+\((\d{4})[a-z]?\)")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def expand_numeric_citation(body: str) -> list[int]:
    """'1,3-5' -> [1, 3, 4, 5] (admite guion y raya)."""
    out: list[int] = []
    for part in body.split(","):
        rng = re.split(r"[-–]", part)
        if len(rng) == 2 and rng[0].isdigit() and rng[1].isdigit() and 0 <= int(rng[1]) - int(rng[0]) <= 50:
            out += list(range(int(rng[0]), int(rng[1]) + 1))
        elif part.strip().isdigit():
            out.append(int(part))
    return out


def anchor_window(text: str, anchor: str | None) -> str:
    """Oracion que contiene el ancla +-1 oracion; si el ancla no esta, todo el segmento."""
    sents = _SENT_SPLIT.split(text)
    if not anchor:
        return text
    norm = re.sub(r"\s+", " ", anchor).strip().lower()[:80]
    for i, snt in enumerate(sents):
        if norm and norm in re.sub(r"\s+", " ", snt).lower():
            return " ".join(sents[max(0, i - 1): i + 2])
    flat = re.sub(r"\s+", " ", text).lower()
    k = flat.find(norm) if norm else -1
    if k >= 0:  # el ancla cruza el limite de oraciones: ventana por caracteres
        return flat[max(0, k - 200): k + len(norm) + 200]
    return text


class CitationContextLinker:
    """Localiza marcadores en los segmentos y enlaza claim <-> ref."""

    def __init__(self, tracer: TraceRecorder) -> None:
        self.tracer = tracer

    @staticmethod
    def _mentions(text: str, ref: ReferenceEntry) -> bool:
        for mk in ref.citation_markers:
            if mk.startswith("["):
                n = mk.strip("[]")
                if re.search(rf"\[(?:[\d,\s\-–]*\b)?{n}\b(?:[\d,\s\-–]*)\]", text):
                    return True
            else:
                surname, _, year = mk.partition(" et al., ")
                if re.search(rf"{re.escape(surname)}[^()\n]{{0,40}}{year}", text):
                    return True
        return False

    @staticmethod
    def _refs_in_window(window: str, refs: list[ReferenceEntry]) -> set[str]:
        found: set[str] = set()
        nums = {n for m in NUM_CITE.finditer(window) for n in expand_numeric_citation(m.group(1))}
        pairs = {(m.group(1).split()[0].rstrip(",").lower(), re.sub(r"\D", "", m.group(1))[:4]) for m in AUTHOR_YEAR.finditer(window)}
        pairs |= {(m.group(1).lower(), m.group(2)) for m in NARRATIVE_AY.finditer(window)}
        # parentesis con varias citas: '(Bowman et al., 2015; Williams et al., 2018)' o '(Smith and Lee, 2019)'
        for grp in re.finditer(r"\(([^()]*\b(?:19|20)\d{2}[a-z]?[^()]*)\)", window):
            for piece in grp.group(1).split(";"):
                mm = re.match(r"\s*(?:e\.g\.,?\s*|see\s+)?([A-ZÁÉÍÓÚÑ][A-Za-záéíóúñ'\-]+)(?:\s+(?:et al\.?|and|&)\s*[A-Za-z'\-]*)?,?\s+((?:19|20)\d{2})", piece)
                if mm:
                    pairs.add((mm.group(1).lower(), mm.group(2)))
        for ref in refs:
            if any(mk.startswith("[") and mk.strip("[]").isdigit() and int(mk.strip("[]")) in nums for mk in ref.citation_markers):
                found.add(ref.ref_id)
                continue
            if ref.parsed_authors and ref.parsed_year:
                sn = surname_of(ref.parsed_authors[0]).strip().lower()
                if (sn, str(ref.parsed_year)) in pairs:
                    found.add(ref.ref_id)
        return found

    def link(self, state: ResearchRunState) -> dict[str, list[str]]:
        """Devuelve y guarda en ``state.metadata['claim_refs']``: claim_id -> [ref_id]."""
        claim_refs: dict[str, list[str]] = {}
        with self.tracer.span("bibliography", "link_citation_context", "transform", step=0,
                              caused_by=state.last_stage_event_id) as sp:
            body = [s for s in state.segments.values() if s.content_type != "reference_entry"]
            for ref in list(state.references.values()):
                ids = [s.segment_id for s in body if self._mentions(s.text, ref)]
                state.references[ref.ref_id] = ref.model_copy(update={"in_text_mention_segment_ids": ids})
            refs = list(state.references.values())
            by_marker = {mk: r.ref_id for r in refs for mk in r.citation_markers}
            for claim in state.claims.values():
                anchor = state.metadata.get("claim_anchors", {}).get(claim.claim_id)
                found: set[str] = set()
                # Fase 1: regex numerico / autor-anio en +-1 oracion del verbatim_anchor
                for sid in claim.supporting_segment_ids:
                    seg = state.segments.get(sid)
                    if seg is not None:
                        found |= self._refs_in_window(anchor_window(seg.text, anchor), refs)
                # Fase 2: respaldo con los cited_ref_markers del prompt
                for mk in state.metadata.get("claim_markers", {}).get(claim.claim_id, []):
                    if mk in by_marker:
                        found.add(by_marker[mk])
                if not found:  # ultimo recurso (comportamiento previo): referencias mencionadas en los segmentos de la afirmacion
                    for ref in refs:
                        if set(claim.supporting_segment_ids) & set(ref.in_text_mention_segment_ids) and (
                            claim.claim_type == "citation_attribution" or self._mentions(claim.statement, ref)
                        ):
                            found.add(ref.ref_id)
                if found:
                    claim_refs[claim.claim_id] = [r.ref_id for r in refs if r.ref_id in found]
            state.metadata["claim_refs"] = claim_refs
            sp.metric("n_links", sum(len(v) for v in claim_refs.values()))
            sp.summarize(f"{len(claim_refs)} afirmaciones enlazadas a referencias")
        state.last_stage_event_id = self.tracer.last_event_id
        return claim_refs
