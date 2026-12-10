"""DocumentUnderstandingProfile + ExtractedClaims (Fase 0). Perfil ANTES de cualquier SubQuestion."""

from __future__ import annotations

import re

from culsans_research.agents.llm_utils import call_validated
from culsans_research.domain.llm_outputs import ClaimExtractionBatch, ProfileDraft
from culsans_research.domain.schemas import DocumentUnderstandingProfile, ExtractedClaim
from culsans_research.domain.state import ResearchRunState
from culsans_research.ports.llm import StructuredLLMPort
from culsans_research.prompts.loader import load_prompt
from culsans_research.tracing import TraceRecorder


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


MAX_CLAIMS = 15
RESERVED_TYPES = ("citation_attribution", "metric_or_value")  # cupo para atribuciones con cita y cifras
RESERVED_SLOTS = 4


def select_claims(drafts: list, max_claims: int, reserved: int = RESERVED_SLOTS) -> list:
    """Las ``max_claims`` de mayor criticidad, reservando hasta ``reserved`` plazas para atribuciones con cita y cifras
    (si no, las afirmaciones de resultados las desplazan y E1/E3 quedan sin extraer)."""
    ranked = sorted(drafts, key=lambda d: -d.criticality)
    keep = ranked[:max_claims]
    extra = [d for d in ranked[max_claims:] if d.claim_type in RESERVED_TYPES]
    have = sum(d.claim_type in RESERVED_TYPES for d in keep)
    need = min(max(0, reserved - have), len(extra), max_claims)
    if need:
        pool = [d for d in reversed(keep) if d.claim_type not in RESERVED_TYPES][:need]  # las de menor criticidad no reservadas
        drop = {id(d) for d in pool}
        keep = [d for d in keep if id(d) not in drop] + extra[:len(pool)]
    return sorted(keep, key=lambda d: -d.criticality)


PROFILE_EXCERPT_CHARS = 450  # el perfil juzga tipo, idioma y estructura: basta el inicio de cada segmento
PROFILE_BUDGET_CHARS = 24_000  # ~6k tokens; el documento completo llegaba a 60k tokens ($0.10 y 38 s en una corrida real)


def profile_view(segs: list, per_segment: int = PROFILE_EXCERPT_CHARS, budget: int = PROFILE_BUDGET_CHARS) -> list:
    """Vista reducida para el perfilador: extracto de cada segmento y, si aun excede el presupuesto, una muestra repartida
    (siempre primeros y ultimos segmentos). Las afirmaciones se siguen extrayendo del texto COMPLETO."""
    cut = [s.model_copy(update={"text": s.text if len(s.text) <= per_segment else s.text[:per_segment].rstrip() + " [...]"})
           for s in segs]
    if sum(len(s.text) for s in cut) <= budget or len(cut) <= 8:
        return cut
    keep_head, keep_tail = cut[:6], cut[-3:]
    middle = cut[6:-3]
    left = budget - sum(len(s.text) for s in keep_head + keep_tail)
    avg = max(1, sum(len(s.text) for s in middle) // max(1, len(middle)))
    n = max(0, min(len(middle), left // avg))
    step = len(middle) / n if n else 0
    sampled = [middle[int(i * step)] for i in range(n)] if n else []
    return keep_head + sampled + keep_tail


class DocumentProfiler:
    def __init__(self, tracer: TraceRecorder, llm: StructuredLLMPort) -> None:
        self.tracer, self.llm = tracer, llm

    async def profile(self, state: ResearchRunState) -> DocumentUnderstandingProfile:
        prompt = load_prompt("document_profiler")
        segs = sorted(state.segments.values(), key=lambda s: s.order_index)
        system, user = prompt.render(segments=profile_view([s for s in segs if s.content_type != "reference_entry"]))
        with self.tracer.span("ingestion", "infer_structure", "transform", step=0,
                              inputs=[s.segment_id for s in segs]) as sp:
            res = await call_validated(self.llm, task="document_profiler_v1", system=system, user=user, response_model=ProfileDraft)
            d: ProfileDraft = res.value  # type: ignore[assignment]
            assert state.document is not None
            prof = DocumentUnderstandingProfile(
                document_id=state.document.document_id, run_id=state.run_id,
                sections_map=[
                    {"segment_id": s.segment_id, "section": s.inferred_section, "heading_path": s.heading_path}
                    for s in segs
                ],
                created_by_event_id=sp.event_id, **d.model_dump(),
            )
            state.profile = prof
            state.charge(res)
            sp.set_outputs(prof.profile_id)
            sp.payload = {"prompt": prompt.sha256}
            sp.metric("structure_confidence", prof.structure_confidence)
            sp.summarize(f"Perfil: {prof.document_type}, structure_confidence={prof.structure_confidence:.2f}")
            if prof.structure_confidence < 0.6:
                sp.warn()
        state.last_stage_event_id = self.tracer.last_event_id
        return prof


class ClaimExtractor:
    """Prompt 1 (planner_router.extract_claims). Rechaza ids inexistentes y anclas que no estan literalmente."""

    def __init__(self, tracer: TraceRecorder, llm: StructuredLLMPort, max_claims: int = MAX_CLAIMS) -> None:
        self.tracer, self.llm, self.max_claims = tracer, llm, max_claims

    async def extract(self, state: ResearchRunState) -> list[ExtractedClaim]:
        assert state.profile is not None and state.document is not None
        prompt = load_prompt("claim_extractor")
        segs = [s for s in sorted(state.segments.values(), key=lambda s: s.order_index) if s.content_type != "reference_entry"]
        system, user = prompt.render(profile=state.profile, segments=segs, max_claims=self.max_claims + RESERVED_SLOTS)

        def problem(c) -> str | None:
            missing = [i for i in c.supporting_segment_ids if i not in state.segments]
            if missing:
                return f"segment_id inexistentes: {missing}"
            blob = _norm(" ".join(state.segments[i].text for i in c.supporting_segment_ids))
            if _norm(c.verbatim_anchor) not in blob:
                return f"verbatim_anchor no aparece literalmente en {c.supporting_segment_ids}: {c.verbatim_anchor!r}"
            return None

        def validate(batch: ClaimExtractionBatch) -> None:
            # Solo se reintenta (otra llamada de ~$0.11) si NINGUNA afirmacion es valida; las invalidas se descartan despues.
            errors = [e for c in batch.claims if (e := problem(c))]
            if errors and len(errors) == len(batch.claims):
                raise ValueError(errors[0])

        with self.tracer.span("planner_router", "extract_claims", "transform", step=0,
                              caused_by=state.last_stage_event_id, inputs=[state.profile.profile_id]) as sp:
            res = await call_validated(self.llm, task="claim_extractor_v1", system=system, user=user,
                                       response_model=ClaimExtractionBatch, validator=validate)
            batch: ClaimExtractionBatch = res.value  # type: ignore[assignment]
            out: list[ExtractedClaim] = []
            valid = [c for c in batch.claims if problem(c) is None]
            dropped = len(batch.claims) - len(valid)
            top = select_claims(valid, self.max_claims)
            for d in top:
                claim = ExtractedClaim(
                    document_id=state.document.document_id, run_id=state.run_id, statement=d.statement,
                    claim_type=d.claim_type, supporting_segment_ids=d.supporting_segment_ids,
                    criticality=d.criticality, created_by_event_id=sp.event_id,
                )
                state.claims[claim.claim_id] = claim
                out.append(claim)
                state.metadata.setdefault("claim_anchors", {})[claim.claim_id] = d.verbatim_anchor
                if d.cited_ref_markers:
                    state.metadata.setdefault("claim_markers", {})[claim.claim_id] = d.cited_ref_markers
            state.charge(res)
            sp.set_outputs(*[c.claim_id for c in out])
            sp.payload = {"prompt": prompt.sha256}
            sp.metric("n_claims", len(out))
            sp.summarize(f"{len(out)} afirmaciones extraidas y ancladas" + (f" ({dropped} descartadas por ancla invalida)" if dropped else ""))
        state.last_stage_event_id = self.tracer.last_event_id
        return out
