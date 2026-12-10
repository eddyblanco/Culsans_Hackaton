"""Barrido acotado de fidelidad de citas.

El extractor de afirmaciones conserva las ~20 de mayor criticidad y las frases de contexto que atribuyen algo a una obra citada
("RoBERTa (Liu et al., 2019) showed ...") quedan fuera: una atribucion invertida ahi (E3) nunca se compara con la obra citada. Aqui se
anaden, de forma determinista y con tope, afirmaciones ``citation_attribution`` para las frases con cita no cubiertas; el resto del
ciclo (subpregunta ``citation_verification``, texto del trabajo citado, prompt de fidelidad) las trata como cualquier otra."""

from __future__ import annotations

import re

from culsans_research.bibliography.extractor import _SENT_SPLIT, CitationContextLinker
from culsans_research.domain.schemas import ExtractedClaim
from culsans_research.domain.state import ResearchRunState
from culsans_research.tracing import TraceRecorder

SWEEP_CRITICALITY = 0.66  # >= 0.65: entra en la auditoria de citas, pero por debajo de las criticas (0.75)
_ASSERTS = re.compile(
    r"\b(show(?:ed|s|n)?|found|find|demonstrat\w+|propos\w+|introduc\w+|report\w+|achiev\w+|outperform\w*|improv\w+|"
    r"degrad\w+|reduc\w+|increas\w+|confirm\w+|suggest\w+|prov\w+|present\w+|obtain\w+|reach\w+|better|worse|"
    r"mostr\w+|encontr\w+|demuestr\w+|propon\w+|mejor\w+)\b", re.IGNORECASE)
MAX_SENTENCE_CHARS = 320


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def sweep_candidates(state: ResearchRunState, limit: int) -> list[tuple[str, str, list[str]]]:
    """(segment_id, frase, ref_ids) de frases con cita que ningun claim cubre, las mas asertivas primero."""
    refs = list(state.references.values())
    covered = [_norm(a) for a in state.metadata.get("claim_anchors", {}).values() if a]
    covered += [_norm(c.statement) for c in state.claims.values()]
    cands: list[tuple[int, int, str, str, list[str]]] = []
    for seg in sorted(state.segments.values(), key=lambda s: s.order_index):
        if seg.content_type != "prose":
            continue
        for snt in _SENT_SPLIT.split(re.sub(r"\s+", " ", seg.text)):
            snt = snt.strip()
            if not 40 <= len(snt) <= MAX_SENTENCE_CHARS or snt.startswith("|"):
                continue
            ids = sorted(CitationContextLinker._refs_in_window(snt, refs))
            if not ids:
                continue
            ns = _norm(snt)
            if any(a and (a in ns or ns in a) for a in covered):
                continue  # ya hay una afirmacion sobre esta frase
            cands.append((-len(_ASSERTS.findall(snt)), seg.order_index, seg.segment_id, snt, ids))
    cands.sort(key=lambda c: (c[0], c[1]))
    picked, seen = [], set()
    for _, _, sid, snt, ids in cands:
        key = tuple(ids)
        if key in seen:  # una frase por referencia: el lote de fidelidad cubre hasta 3 referencias por paso
            continue
        seen.add(key)
        picked.append((sid, snt, ids))
        if len(picked) >= limit:
            break
    return picked


def add_sweep_claims(state: ResearchRunState, tracer: TraceRecorder, limit: int) -> list[ExtractedClaim]:
    if limit <= 0 or state.document is None:
        return []
    out: list[ExtractedClaim] = []
    with tracer.span("bibliography", "citation_sweep", "transform", step=0, caused_by=state.last_stage_event_id) as sp:
        for sid, snt, _ids in sweep_candidates(state, limit):
            claim = ExtractedClaim(
                document_id=state.document.document_id, run_id=state.run_id, statement=snt, claim_type="citation_attribution",
                supporting_segment_ids=[sid], criticality=SWEEP_CRITICALITY, created_by_event_id=sp.event_id)
            state.claims[claim.claim_id] = claim
            state.metadata.setdefault("claim_anchors", {})[claim.claim_id] = snt.rstrip(".")
            state.metadata.setdefault("sweep_claim_ids", []).append(claim.claim_id)
            out.append(claim)
        sp.set_outputs(*[c.claim_id for c in out])
        sp.metric("n_sweep_claims", float(len(out)))
        sp.summarize(f"{len(out)} frases con cita sin afirmacion anadidas para comprobar su fidelidad")
    state.last_stage_event_id = tracer.last_event_id
    return out
