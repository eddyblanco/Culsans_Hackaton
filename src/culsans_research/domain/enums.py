"""Vocabularios controlados (acciones, estados, tipos).

Se expresan como ``Literal`` para que Pydantic los valide y el JSON Schema enviado al LLM los incluya.
"""

from typing import Literal

RawFormat = Literal["pdf", "docx", "markdown", "latex", "html", "txt", "json", "other"]
SectionName = Literal[
    "title_meta", "abstract", "introduction", "related_work", "methods", "results",
    "discussion", "limitations", "references", "appendix", "other",
]
ContentType = Literal[
    "prose", "table", "equation", "figure_caption", "reference_entry", "code_or_data"
]
DocumentType = Literal[
    "empirical_study", "systematic_review", "theoretical_paper", "preprint",
    "technical_report", "other",
]
ClaimType = Literal[
    "hypothesis", "finding", "methodological_assumption", "metric_or_value",
    "implication", "citation_attribution",
]
VerificationStatus = Literal[
    "unverified", "supported", "partially_supported", "contradicted", "insufficient_evidence"
]
AssessedStatus = Literal[
    "supported", "partially_supported", "contradicted", "insufficient_evidence"
]
InquiryKind = Literal[
    "internal_consistency", "literature_validation", "method_rigor", "data_check",
    "conceptual", "citation_verification",
]
SubQuestionStatus = Literal["pending", "in_progress", "resolved", "paused", "exhausted"]
RoutingAlgorithm = Literal[
    "thompson_sampling", "discounted_thompson", "contextual_thompson", "ucb1", "fallback"
]
OriginScope = Literal["internal_document", "external_source"]
ContradictionScope = Literal["internal_inconsistency", "external_conflict", "method_vs_claim"]
Severity = Literal["low", "medium", "high", "critical"]
AgentName = Literal[
    "ingestion", "planner_router", "retriever_ranker", "verifier_synthesizer",
    "stopper_critic", "bibliography", "orchestrator",
]
TraceAction = Literal[
    "read", "transform", "route", "retrieve", "verify", "synthesize", "decide_stop", "resolve"
]
TraceStatus = Literal["ok", "warning", "error"]
VerdictLabel = Literal[
    "solid_and_consistent", "promising_with_caveats", "major_contradictions_or_gaps", "inconclusive"
]
ResolutionStatus = Literal[
    "resolved_exact", "resolved_fuzzy", "unresolved_ghost", "ambiguous",
    "unindexed_gray_literature", "unverified_gray_source", "lookup_failed",
]
IntegrityStatus = Literal["clean", "retracted", "expression_of_concern", "erratum_present", "unknown"]
ContentAccessLevel = Literal["full_text", "abstract_only", "metadata_only", "unavailable"]
AttributionFidelity = Literal[
    "faithful", "overstated", "misrepresented_contradicts", "unrelated_padding",
    "unverifiable_paywall", "not_checked", "comparative_reference",
]
ScopeMatch = Literal["full", "partial", "mismatch"]

# Fuentes (brazos del router) conocidas por defecto.
SOURCE_DOCUMENT_SEGMENTS = "document_segments"
SOURCE_ACADEMIC_CORPUS = "academic_corpus"
SOURCE_WEB_SEARCH = "web_search"
SOURCE_DATASET_TABLES = "dataset_tables"
SOURCE_CITED_WORK = "cited_work_fulltext"

# Umbrales v3.1 (Seccion 11): cobertura obligatoria / etiqueta global y auditoria de fidelidad de citas.
CRITICAL_CLAIM_THRESHOLD = 0.75
CITATION_AUDIT_THRESHOLD = 0.65
