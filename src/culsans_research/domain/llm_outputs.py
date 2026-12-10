"""Esquemas de salida de los prompts. El LLM NUNCA emite posterior_confidence / confidence / overall_confidence:
la confianza sale solo de Dempster-Shafer (v3.1 A1)."""

from pydantic import Field, field_validator, model_validator

from culsans_research.domain.enums import (
    AssessedStatus,
    AttributionFidelity,
    ClaimType,
    ContradictionScope,
    DocumentType,
    ScopeMatch,
    Severity,
    VerdictLabel,
    VerificationStatus,
)
from culsans_research.domain.schemas import StrictModel


def _check_masses(p_s: float, p_c: float, p_u: float) -> None:
    if abs(p_s + p_c + p_u - 1.0) > 1e-4:
        raise ValueError(f"p_support + p_contradict + p_uncertain debe sumar 1.0 (actual {p_s + p_c + p_u:.4f})")


class ProfileDraft(StrictModel):
    """Salida del perfilado previo (prompt document_profiler_v1; esquema inferido de DocumentUnderstandingProfile)."""

    detected_language: str
    document_type: DocumentType
    structure_confidence: float = Field(ge=0.0, le=1.0)
    executive_summary: str
    core_thesis_or_objective: str
    key_methods_detected: list[str] = Field(default_factory=list)
    key_datasets_or_variables: list[str] = Field(default_factory=list)
    structural_gaps_or_ambiguities: list[str] = Field(default_factory=list)


class ExtractedClaimDraft(StrictModel):
    statement: str
    claim_type: ClaimType
    supporting_segment_ids: list[str] = Field(min_length=1)
    verbatim_anchor: str
    criticality: float = Field(ge=0.0, le=1.0)
    cited_ref_markers: list[str] = Field(default_factory=list)


class ClaimExtractionBatch(StrictModel):
    claims: list[ExtractedClaimDraft]


class EvidenceJudgement(StrictModel):
    evidence_id: str
    scope_match: ScopeMatch
    scope_notes: str
    p_support: float = Field(ge=0.0, le=1.0)
    p_contradict: float = Field(ge=0.0, le=1.0)
    p_uncertain: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _sum_to_one(self) -> "EvidenceJudgement":
        _check_masses(self.p_support, self.p_contradict, self.p_uncertain)
        return self


class DetectedContradiction(StrictModel):
    evidence_id: str
    scope: ContradictionScope
    severity: Severity
    exact_discrepancy: str
    side_a_ref: str
    side_b_ref: str


class ClaimVerificationLLMOutput(StrictModel):
    claim_id: str
    judgements: list[EvidenceJudgement]
    detected_contradictions: list[DetectedContradiction] = Field(default_factory=list)
    aggregate_status: AssessedStatus


class CitationFidelityLLMOutput(StrictModel):
    ref_id: str
    claim_id: str
    attribution_fidelity: AttributionFidelity
    cited_passage_evidence_ids: list[str]
    p_support: float = Field(ge=0.0, le=1.0)
    p_contradict: float = Field(ge=0.0, le=1.0)
    p_uncertain: float = Field(ge=0.0, le=1.0)
    rationale: str
    # Solo con acceso abstract_only o inferior: para acusar tergiversacion el abstract debe contradecir de forma explicita
    # y el LLM debe copiar la frase textual (el codigo comprueba que aparece en los pasajes).
    abstract_explicitly_contradicts: bool = False
    contradicting_quote: str = ""

    @model_validator(mode="after")
    def _sum_to_one(self) -> "CitationFidelityLLMOutput":
        _check_masses(self.p_support, self.p_contradict, self.p_uncertain)
        return self


class ClaimEvaluationDraft(StrictModel):
    """ClaimEvaluationItem sin ``created_by_event_id`` (lo fija el codigo, no el LLM)."""

    claim_id: str
    statement: str
    status: VerificationStatus  # propuesta del LLM: el estado definitivo lo fija el codigo desde las masas D-S
    rationale: str
    @field_validator("status", mode="before")
    @classmethod
    def _unevaluated_alias(cls, v):
        """El prompt muestra las afirmaciones sin evaluar como 'no_evaluada'; se acepta como alias de 'unverified'."""
        return "unverified" if v == "no_evaluada" else v

    supporting_segment_ids: list[str] = Field(default_factory=list)
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    contradiction_ids: list[str] = Field(default_factory=list)


class ScientificVerdictDraft(StrictModel):
    overall_verdict_label: VerdictLabel
    executive_judgment: str
    methodological_assessment: str
    claim_evaluations: list[ClaimEvaluationDraft]
    open_questions_and_gaps: list[str]
    critic_notes: list[str]


class KeywordQuery(StrictModel):
    """Consulta de busqueda externa: 3-6 palabras clave tecnicas EN INGLES (sin signos ni verbos meta)."""

    keywords: list[str] = Field(min_length=1, max_length=8)
