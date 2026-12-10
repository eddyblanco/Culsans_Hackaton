"""ResearchRunState: estado compartido de la ejecucion (mutable de forma controlada)."""

from typing import Any

from pydantic import Field

from culsans_research.domain.schemas import (
    CitationAuditRecord,
    ContradictionRecord,
    DocumentSegment,
    DocumentUnderstandingProfile,
    EvidenceItem,
    ExtractedClaim,
    RawDocumentInput,
    ReferenceEntry,
    RoutingDecision,
    StrictModel,
    SubQuestion,
    TraceEvent,
    VerificationAssessment,
)


class Budget(StrictModel):
    max_steps: int = Field(default=12, ge=1)
    max_tokens: int = Field(default=200_000, ge=1)
    max_time_sec: float = Field(default=600.0, gt=0)
    max_cost_usd: float = Field(default=1.50, gt=0)  # techo duro; se reserva 20% para el cierre
    closing_reserve: float = Field(default=0.20, ge=0.0, lt=1.0)


class ResearchRunState(StrictModel):
    run_id: str
    document: RawDocumentInput | None = None
    budget: Budget = Field(default_factory=Budget)
    step: int = Field(default=0, ge=0)
    tokens_used: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    model_name: str = "default"
    elapsed_sec: float = Field(default=0.0, ge=0.0)
    # Cursor de linaje inter-agente (Arquitectura v2 §2.2)
    last_stage_event_id: str | None = None

    segments: dict[str, DocumentSegment] = Field(default_factory=dict)
    profile: DocumentUnderstandingProfile | None = None
    claims: dict[str, ExtractedClaim] = Field(default_factory=dict)
    subquestions: dict[str, SubQuestion] = Field(default_factory=dict)
    routing_decisions: dict[str, RoutingDecision] = Field(default_factory=dict)
    evidence: dict[str, EvidenceItem] = Field(default_factory=dict)
    contradictions: dict[str, ContradictionRecord] = Field(default_factory=dict)
    assessments: dict[str, VerificationAssessment] = Field(default_factory=dict)
    references: dict[str, ReferenceEntry] = Field(default_factory=dict)
    citation_audits: dict[str, CitationAuditRecord] = Field(default_factory=dict)
    trace_events: dict[str, TraceEvent] = Field(default_factory=dict)
    # Novedad media de cada ronda del bucle (para el detector de novelty decay)
    round_novelty: list[float] = Field(default_factory=list)
    searched_stances: dict[str, int] = Field(default_factory=dict)  # auditoria de sesgo de confirmacion
    metadata: dict[str, Any] = Field(default_factory=dict)

    def charge(self, res) -> None:
        """Contabiliza tokens y coste de una llamada LLM (``LLMCallResult``)."""
        from culsans_research.pricing import cost_usd

        self.tokens_used += res.tokens
        tin = res.input_tokens or (res.tokens if not res.output_tokens else 0)
        self.cost_usd += cost_usd(self.model_name, tin, res.output_tokens)

    def known_ids(self) -> set[str]:
        """Todos los ids de entidades existentes (para rechazar referencias inventadas por el LLM)."""
        ids: set[str] = set()
        for table in (
            self.segments, self.claims, self.subquestions, self.routing_decisions, self.evidence,
            self.contradictions, self.assessments, self.references, self.citation_audits,
        ):
            ids.update(table.keys())
        return ids

    def add_event(self, event: TraceEvent) -> None:
        self.trace_events[event.event_id] = event

    def pending_questions(self) -> list[SubQuestion]:
        return [q for q in self.subquestions.values() if q.status in ("pending", "in_progress")]
