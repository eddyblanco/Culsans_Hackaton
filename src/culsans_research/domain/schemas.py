"""Entidades Pydantic v2 de las 4 capas (Ingesta -> Dictamen). Sigue la Arquitectura Culsans §2.1."""

from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from culsans_research.domain.enums import (
    AgentName,
    AssessedStatus,
    AttributionFidelity,
    ClaimType,
    ContentAccessLevel,
    ContentType,
    ContradictionScope,
    DocumentType,
    InquiryKind,
    IntegrityStatus,
    OriginScope,
    RawFormat,
    ResolutionStatus,
    RoutingAlgorithm,
    SectionName,
    Severity,
    SubQuestionStatus,
    TraceAction,
    TraceStatus,
    VerdictLabel,
    VerificationStatus,
)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:12]}"


def utcnow() -> datetime:
    return datetime.now(UTC)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


# ---------------- CAPA A: INGESTA ----------------
class RawDocumentInput(StrictModel):
    document_id: str = Field(default_factory=lambda: new_id("doc"))
    run_id: str
    source_uri_or_filename: str
    raw_format: RawFormat
    mime_type: str | None = None
    content_hash: str  # SHA-256 del binario/texto original
    ingested_at: datetime = Field(default_factory=utcnow)


class DocumentSegment(StrictModel):
    segment_id: str = Field(default_factory=lambda: new_id("seg"))
    document_id: str
    order_index: int = Field(ge=0)
    inferred_section: SectionName | None = None
    heading_path: list[str] = Field(default_factory=list)
    content_type: ContentType
    text: str
    char_start: int | None = None
    char_end: int | None = None
    page_or_location: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_by_event_id: str | None = None  # evento del trace que creo el segmento (trazabilidad del DAG)


class DocumentUnderstandingProfile(StrictModel):
    profile_id: str = Field(default_factory=lambda: new_id("prof"))
    document_id: str
    run_id: str
    detected_language: str
    document_type: DocumentType
    structure_confidence: float = Field(ge=0.0, le=1.0)
    executive_summary: str
    core_thesis_or_objective: str
    key_methods_detected: list[str] = Field(default_factory=list)
    key_datasets_or_variables: list[str] = Field(default_factory=list)
    structural_gaps_or_ambiguities: list[str] = Field(default_factory=list)
    sections_map: list[dict[str, Any]] = Field(default_factory=list)
    created_by_event_id: str


# ---------------- CAPA B: PLANIFICACION Y ROUTING ----------------
class MassTriplet(StrictModel):
    """Masa D-S sobre {S, C}: m(S), m(C), m(Omega). ``quality`` ordena versiones de una misma fuente
    (0 = abstract/metadatos, 1 = texto completo o documento interno): una version mejor REEMPLAZA a la previa."""

    s: float = Field(default=0.0, ge=0.0, le=1.0)
    c: float = Field(default=0.0, ge=0.0, le=1.0)
    omega: float = Field(default=1.0, ge=0.0, le=1.0)
    quality: int = Field(default=1, ge=0)

    @model_validator(mode="after")
    def _sum(self) -> "MassTriplet":
        if abs(self.s + self.c + self.omega - 1.0) > 1e-4:
            raise ValueError("m(S)+m(C)+m(Omega) debe sumar 1.0")
        return self


class ExtractedClaim(StrictModel):
    claim_id: str = Field(default_factory=lambda: new_id("clm"))
    document_id: str
    run_id: str
    statement: str
    claim_type: ClaimType
    supporting_segment_ids: list[str] = Field(min_length=1)
    criticality: float = Field(ge=0.0, le=1.0)
    # Ignorancia pura: m(S)=m(C)=0, m(Omega)=1 => confianza 0.0 (la fija el codigo, nunca el LLM)
    current_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    verification_status: VerificationStatus = "unverified"
    # Una entrada por documento fuente independiente (clave = source_document_key)
    evidence_ledger_by_source: dict[str, MassTriplet] = Field(default_factory=dict)
    evaluated_with_evidence_steps: int = Field(default=0, ge=0)
    created_by_event_id: str


class SubQuestion(StrictModel):
    question_id: str = Field(default_factory=lambda: new_id("sq"))
    run_id: str
    parent_question_id: str | None = None
    target_claim_ids: list[str] = Field(min_length=1)
    question_text: str
    inquiry_kind: InquiryKind
    priority: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    attempts: int = Field(default=0, ge=0)
    max_attempts: int = Field(default=3, ge=1)
    status: SubQuestionStatus = "pending"
    novelty_history: list[float] = Field(default_factory=list)
    created_by_event_id: str


class RoutingDecision(StrictModel):
    decision_id: str = Field(default_factory=lambda: new_id("rt"))
    run_id: str
    step: int = Field(ge=0)
    question_id: str
    selected_source_id: str
    routing_algorithm: RoutingAlgorithm
    sampled_scores: dict[str, float]
    context_features: dict[str, Any] = Field(default_factory=dict)
    reward_assigned: float | None = Field(default=None, ge=0.0, le=1.0)
    created_by_event_id: str


# ---------------- CAPA C: EVIDENCIA, VERIFICACION Y TRAZABILIDAD ----------------
class EvidenceItem(StrictModel):
    evidence_id: str = Field(default_factory=lambda: new_id("ev"))
    run_id: str
    step: int = Field(ge=0)
    question_id: str
    source_id: str
    origin_scope: OriginScope
    locator: str  # segment_id, DOI, URL, arXiv ID, tabla
    supporting_segment_ids: list[str] = Field(default_factory=list)
    content: str
    relevance_score: float = Field(ge=0.0, le=1.0)
    ranker_score: float | None = None
    credibility_score: float = Field(ge=0.0, le=1.0)
    novelty_score: float = Field(ge=0.0, le=1.0)
    embedding_ref: str | None = None
    # Documento fuente (DOI/ID canonico, URL base o "internal_document"): unidad de independencia D-S
    source_document_key: str = "internal_document"
    access_level: ContentAccessLevel | None = None
    created_by_event_id: str


class ContradictionRecord(StrictModel):
    contradiction_id: str = Field(default_factory=lambda: new_id("ctr"))
    run_id: str
    claim_id: str | None = None
    scope: ContradictionScope
    severity: Severity
    description: str
    side_a_ref: str  # segment_id o evidence_id
    side_b_ref: str
    uncertainty_metric: float | None = None
    created_by_event_id: str


class VerificationAssessment(StrictModel):
    assessment_id: str = Field(default_factory=lambda: new_id("va"))
    run_id: str
    step: int = Field(ge=0)
    question_id: str
    claim_ids: list[str]
    verdict_status: AssessedStatus
    conclusion_summary: str
    supporting_segment_ids: list[str] = Field(default_factory=list)
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    contradicting_evidence_ids: list[str] = Field(default_factory=list)
    contradiction_ids: list[str] = Field(default_factory=list)
    prior_confidence: float = Field(ge=0.0, le=1.0)
    posterior_confidence: float = Field(ge=0.0, le=1.0)
    # {"support": m(S), "contradict": m(C), "uncertain": m(Omega), "conflict_k": K}
    belief_mass: dict[str, float] | None = None
    entropy_score: float | None = Field(default=None, ge=0.0)
    created_by_event_id: str

    @model_validator(mode="after")
    def validate_dempster_shafer_masses(self) -> "VerificationAssessment":
        if self.belief_mass is not None:
            total = sum(
                v for k, v in self.belief_mass.items() if k in {"support", "contradict", "uncertain"}
            )
            if abs(total - 1.0) > 1e-4:
                raise ValueError(f"Las masas de creencia D-S deben sumar 1.0 (actual: {total:.4f})")
        return self


class TraceEvent(StrictModel):
    event_id: str = Field(default_factory=lambda: new_id("evt"))
    run_id: str
    step: int = Field(ge=0)
    timestamp: datetime = Field(default_factory=utcnow)
    agent: AgentName
    substage: str
    action: TraceAction
    caused_by_event_id: str | None = None
    input_refs: list[str] = Field(default_factory=list)
    output_refs: list[str] = Field(default_factory=list)
    data_flow_summary: str
    payload_hash: str | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    status: TraceStatus = "ok"


# ---------------- BIBLIOGRAFIA (§3.1 del doc de revision) ----------------
class ReferenceEntry(StrictModel):
    ref_id: str = Field(default_factory=lambda: new_id("ref"))
    document_id: str
    run_id: str
    raw_citation_text: str
    citation_markers: list[str] = Field(default_factory=list)
    parsed_title: str | None = None
    parsed_authors: list[str] = Field(default_factory=list)
    parsed_year: int | None = None
    parsed_doi_or_arxiv: str | None = None
    in_text_mention_segment_ids: list[str] = Field(default_factory=list)
    created_by_event_id: str


class CitationAuditRecord(StrictModel):
    citation_audit_id: str = Field(default_factory=lambda: new_id("caud"))
    run_id: str
    ref_id: str
    linked_claim_ids: list[str] = Field(default_factory=list)
    resolution_status: ResolutionStatus
    canonical_doi_or_id: str | None = None
    matched_metadata_similarity: float = Field(ge=0.0, le=1.0)
    integrity_status: IntegrityStatus
    retraction_details: str | None = None
    content_access_level: ContentAccessLevel
    attribution_fidelity: AttributionFidelity = "not_checked"
    source_excerpt_evidence_id: str | None = None
    rationale: str | None = None
    severity: Severity | None = None  # low (gris indexada), medium (gris sin verificar), critical (fantasma)
    # True solo si el propio abstract contradice de forma explicita la afirmacion (unica excepcion a la guardia)
    abstract_explicit_contradiction: bool = False
    created_by_event_id: str

    @model_validator(mode="after")
    def abstract_only_cannot_accuse_misrepresentation(self) -> "CitationAuditRecord":
        """Guardia abstract_only: sin texto completo NO se acusa ``misrepresented_contradicts`` (se fuerza
        ``unverifiable_paywall``), salvo contradiccion explicita en el abstract."""
        if (self.attribution_fidelity == "misrepresented_contradicts" and self.content_access_level != "full_text"
                and not self.abstract_explicit_contradiction):
            self.__dict__["attribution_fidelity"] = "unverifiable_paywall"
        return self


# ---------------- CAPA D: DICTAMEN ----------------
class ClaimEvaluationItem(StrictModel):
    claim_id: str
    statement: str
    status: VerificationStatus  # 'unverified' = nunca evaluada (distinta de 'evaluada sin evidencia suficiente')
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str
    supporting_segment_ids: list[str] = Field(default_factory=list)
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    contradiction_ids: list[str] = Field(default_factory=list)
    created_by_event_id: str


class ScientificVerdict(StrictModel):
    verdict_id: str = Field(default_factory=lambda: new_id("vrd"))
    run_id: str
    document_id: str
    generated_at: datetime = Field(default_factory=utcnow)
    overall_verdict_label: VerdictLabel
    overall_confidence: float = Field(ge=0.0, le=1.0)
    executive_judgment: str
    methodological_assessment: str
    claim_evaluations: list[ClaimEvaluationItem]
    contradictions: list[ContradictionRecord]
    open_questions_and_gaps: list[str]
    stopping_decision: dict[str, Any]
    critic_notes: list[str]
    audit_trail_summary: dict[str, Any]
    bibliography_audit: list[CitationAuditRecord] = Field(default_factory=list)
    # ghost_citations_count, retracted_citations_count, misrepresented_citations_count
    bibliography_metrics: dict[str, int] = Field(default_factory=dict)
    # Metricas de cobertura v3.1 (A4)
    claim_verification_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    critical_claim_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    external_contrast_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    audit_complete: bool = False
    bibliography_verification_sufficient: bool = False
    # Revision humana (v3.2 D4): el dictamen es un borrador automatico hasta que una persona lo confirme
    publication_status: Literal["automated_draft", "human_verified"] = "automated_draft"
    human_review_required: bool = True
    stopping_reason: str = ""
    created_by_event_id: str
