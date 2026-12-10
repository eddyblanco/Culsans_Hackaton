"""Agente 1: priorizacion de subpreguntas + seleccion de fuente (bandit)."""

from __future__ import annotations

from culsans_research.domain.enums import CITATION_AUDIT_THRESHOLD, CRITICAL_CLAIM_THRESHOLD, InquiryKind
from culsans_research.domain.schemas import ExtractedClaim, RoutingDecision, SubQuestion
from culsans_research.domain.state import ResearchRunState
from culsans_research.math_core.prioritization import PriorityWeights, priority_score
from culsans_research.math_core.priors import allowed_sources
from culsans_research.ports.bandits import BanditPolicyPort
from culsans_research.tracing import TraceRecorder

QUESTION_TEMPLATES: dict[str, str] = {
    "internal_consistency": "¿Es consistente internamente la afirmación «{s}» con el resto del documento (tablas, resumen, conclusiones)?",
    "literature_validation": "¿La literatura externa respalda la afirmación «{s}»?",
    "method_rigor": "¿El método descrito sostiene metodológicamente la afirmación «{s}» (correlación vs. causalidad, muestreo, controles)?",
    "data_check": "¿Las cifras de «{s}» coinciden con los datos y tablas reportados?",
    "conceptual": "¿Es conceptualmente coherente y no sobre-generalizada la afirmación «{s}»?",
    "citation_verification": "¿El trabajo citado respalda realmente lo que el documento afirma en «{s}»?",
}


THEORETICAL_METHOD_TEMPLATE = (
    "¿Es lógicamente consistente la afirmación «{s}» con las premisas, definiciones y derivaciones del propio documento?"
)
CITATION_QUOTA = 4  # si hay citation_verification pendientes, al menos 1 de cada 4 pasos despacha la de mayor prioridad
CITATION_QUOTA_UNCHECKED = 3  # ... 1 de cada 3 mientras haya citas de afirmaciones >= 0.65 con fidelidad not_checked


def kinds_for(
    claim: ExtractedClaim, has_citation: bool, has_tables: bool = False, cited_work_available: bool = True,
    crit_threshold: float = CRITICAL_CLAIM_THRESHOLD,
) -> list[InquiryKind]:
    """Generacion determinista de subpreguntas: max 2 por afirmacion critica (>=0.75), 1 por no critica."""
    ks: list[InquiryKind] = []
    cites = claim.claim_type == "citation_attribution" or (has_citation and claim.criticality >= CITATION_AUDIT_THRESHOLD)
    if cites:
        ks.append("citation_verification" if cited_work_available else "literature_validation")
    by_type: dict[str, list[InquiryKind]] = {
        # Con tablas: las criticas validan primero contra las tablas (data_check) y despues entre secciones; las no criticas
        # (p. ej. una cifra repetida en resumen y conclusiones) usan consistencia interna, que no depende de haber leido bien las tablas.
        "metric_or_value": (["data_check", "internal_consistency"] if claim.criticality >= crit_threshold else ["internal_consistency"])
        if has_tables else ["internal_consistency"],
        "finding": ["internal_consistency", "literature_validation"],
        "hypothesis": ["internal_consistency", "literature_validation"],
        "methodological_assumption": ["method_rigor"],
        "implication": ["method_rigor"],
        "citation_attribution": [],
    }
    ks += by_type[claim.claim_type]
    out: list[InquiryKind] = []
    for k in ks:
        if k not in out:
            out.append(k)
    return out[: 2 if claim.criticality >= crit_threshold else 1]


class PlannerRouterAgent:
    def __init__(
        self, tracer: TraceRecorder, bandit: BanditPolicyPort, available_sources: list[str],
        weights: PriorityWeights | None = None, coverage_first: bool = True,
    ) -> None:
        self.tracer, self.bandit = tracer, bandit
        self.coverage_first = coverage_first  # evaluacion minima: toda afirmacion recibe >= 1 evaluacion antes de repetir otra
        self.available = list(available_sources)
        self.disabled: set[str] = set()  # brazos caidos en tiempo de ejecucion (p. ej. corpus externo no disponible)
        self.weights = weights or PriorityWeights()

    def decompose(self, state: ResearchRunState) -> list[SubQuestion]:
        """Una SubQuestion por (afirmacion, tipo de indagacion). Determinista (sin LLM): SUPUESTO de diseno."""
        claim_refs = state.metadata.get("claim_refs", {})
        made: list[SubQuestion] = []
        with self.tracer.span("planner_router", "decompose_subquestions", "transform", step=state.step,
                              caused_by=state.last_stage_event_id, inputs=list(state.claims)) as sp:
            for claim in state.claims.values():
                resolvable = self._has_resolvable_citation(state, claim.claim_id)
                for kind in kinds_for(claim, bool(claim_refs.get(claim.claim_id)), "dataset_tables" in self.available,
                                      "cited_work_fulltext" in self.available and resolvable):
                    if not allowed_sources(kind, self.available):
                        continue  # ninguna fuente permitida para este tipo de indagacion
                    q = SubQuestion(
                        run_id=state.run_id, target_claim_ids=[claim.claim_id], inquiry_kind=kind,
                        question_text=self._question_text(state, kind, claim.statement),
                        priority=priority_score([claim.criticality], 0.0, [], 0, self.weights),
                        max_attempts=2 if kind == "citation_verification" else 3,  # cada intento lee hasta 3 referencias
                        created_by_event_id=sp.event_id,
                    )
                    state.subquestions[q.question_id] = q
                    made.append(q)
            sp.set_outputs(*[q.question_id for q in made])
            sp.metric("n_subquestions", len(made))
            sp.summarize(f"{len(made)} subpreguntas creadas desde {len(state.claims)} afirmaciones")
        state.last_stage_event_id = self.tracer.last_event_id
        return made

    @staticmethod
    def _has_resolvable_citation(state: ResearchRunState, claim_id: str) -> bool:
        """Hay al menos una referencia ligada a la afirmacion con id canonico (DOI/arXiv/...) del que leer texto. Las citas de
        literatura gris sin id canonico no generan ``citation_verification``: gastaban pasos sin poder leer nada."""
        refs = set(state.metadata.get("claim_refs", {}).get(claim_id, []))
        audits = state.citation_audits.values()
        if not state.citation_audits:
            return True  # sin auditoria bibliografica (modo interno/tests): no se puede saber; se mantiene el comportamiento previo
        return any(a.ref_id in refs and a.canonical_doi_or_id for a in audits)

    @staticmethod
    def _unchecked_citations(state: ResearchRunState) -> bool:
        """Hay citas ligadas a afirmaciones con criticidad >= 0.65 cuya fidelidad sigue en ``not_checked``."""
        return any(
            a.attribution_fidelity == "not_checked" and any(
                state.claims[c].criticality >= CITATION_AUDIT_THRESHOLD for c in a.linked_claim_ids if c in state.claims)
            for a in state.citation_audits.values())

    @staticmethod
    def _unevaluated_first(state: ResearchRunState, pending: list[SubQuestion]) -> list[SubQuestion]:
        """Subpreguntas sin intentos de afirmaciones que aun no tienen NINGUNA evaluacion con evidencia (cobertura minima)."""
        return [q for q in pending if q.attempts == 0 and any(
            c in state.claims and state.claims[c].evaluated_with_evidence_steps == 0 for c in q.target_claim_ids)]

    @staticmethod
    def _question_text(state: ResearchRunState, kind: str, statement: str) -> str:
        if kind == "method_rigor" and state.profile is not None and state.profile.document_type == "theoretical_paper":
            return THEORETICAL_METHOD_TEMPLATE.format(s=statement)  # teorico: prima la consistencia logica interna
        return QUESTION_TEMPLATES[kind].format(s=statement)

    def _refresh_priority(self, state: ResearchRunState, q: SubQuestion) -> float:
        crits = [state.claims[c].criticality for c in q.target_claim_ids]
        p = priority_score(crits, q.confidence, q.novelty_history, q.attempts, self.weights)
        if q.priority != 1.0 or q.attempts > 0:  # prioridad 1.0 fijada (cita retractada) se respeta
            q.priority = p
        return q.priority

    def select(self, state: ResearchRunState) -> tuple[SubQuestion, RoutingDecision] | None:
        with self.tracer.span("planner_router", "score_subquestions", "transform", step=state.step, caused_by=state.last_stage_event_id) as sp:
            for q in state.subquestions.values():
                if q.status in ("pending", "in_progress") and q.attempts >= q.max_attempts:
                    q.status = "exhausted"
                elif q.status in ("pending", "in_progress") and not self.options_for(state, q, set()):
                    q.status = "exhausted"  # sin brazo permitido/habilitado (p. ej. corpus externo caido)
            pending = state.pending_questions()
            for q in pending:
                self._refresh_priority(state, q)
            sp.set_inputs(*[q.question_id for q in pending])
            sp.metric("n_pending", len(pending))
            if not pending:
                sp.summarize("sin subpreguntas pendientes")
                state.last_stage_event_id = self.tracer.last_event_id
                return None
            pool = pending
            since = state.metadata.get("steps_since_citation", 0)
            cites = [x for x in pending if x.inquiry_kind == "citation_verification"]
            quota = CITATION_QUOTA_UNCHECKED if self._unchecked_citations(state) else CITATION_QUOTA
            if cites and since >= quota - 1:  # cuota reservada: 1 de cada 4 pasos (1 de cada 3 con citas sin comprobar)
                pool = cites
            elif self.coverage_first:
                fresh = self._unevaluated_first(state, pending)
                if fresh:
                    pool = fresh
            q = max(pool, key=lambda x: (x.priority, -x.attempts))  # empate: la de menos intentos; luego orden de insercion
            state.metadata["steps_since_citation"] = 0 if q.inquiry_kind == "citation_verification" else since + 1
            sp.set_outputs(q.question_id)
            sp.metric("priority", q.priority)
            sp.summarize(f"Seleccionada {q.question_id} (prioridad {q.priority:.3f}, {q.inquiry_kind})")
        q.status = "in_progress"
        q.attempts += 1
        dec = self.route(state, q, exclude=set())
        assert dec is not None
        return q, dec

    def options_for(self, state: ResearchRunState, q: SubQuestion, exclude: set[str]) -> list[str]:
        opts = [s for s in allowed_sources(q.inquiry_kind, self.available) if s not in exclude and s not in self.disabled]
        theoretical = state.profile is not None and state.profile.document_type == "theoretical_paper"
        if theoretical and q.inquiry_kind == "method_rigor" and q.attempts <= 1 and "document_segments" in opts:
            return ["document_segments"]  # primer pase de un articulo teorico: logica interna del documento
        return opts

    def route(self, state: ResearchRunState, q: SubQuestion, exclude: set[str]) -> RoutingDecision | None:
        """Elige un brazo PERMITIDO (matriz de priors) para ``q``; ``exclude`` = brazos ya probados sin candidatos."""
        options = self.options_for(state, q, exclude)
        if not options:
            return None
        with self.tracer.span("planner_router", "bandit_select", "route", step=state.step, inputs=[q.question_id]) as sp2:
            ctx = {"inquiry_kind": q.inquiry_kind,
                   "document_type": state.profile.document_type if state.profile else "other"}
            arm, scores = self.bandit.select_arm(options, ctx)
            dec = RoutingDecision(
                run_id=state.run_id, step=state.step, question_id=q.question_id, selected_source_id=arm,
                routing_algorithm=self.bandit.algorithm,  # type: ignore[arg-type]
                sampled_scores=scores, context_features=ctx, created_by_event_id=sp2.event_id,
            )
            state.routing_decisions[dec.decision_id] = dec
            sp2.set_outputs(dec.decision_id)
            sp2.summarize(f"Ruteo -> {arm} ({self.bandit.algorithm})")
        state.last_stage_event_id = self.tracer.last_event_id
        return dec
