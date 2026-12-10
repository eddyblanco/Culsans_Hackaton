import pytest
from pydantic import ValidationError

from culsans_research.domain.llm_outputs import EvidenceJudgement
from culsans_research.domain.schemas import (
    ExtractedClaim,
    SubQuestion,
    TraceEvent,
    VerificationAssessment,
)


def test_extra_fields_forbidden():
    with pytest.raises(ValidationError):
        TraceEvent(run_id="r", step=0, agent="ingestion", substage="x", action="read",
                   data_flow_summary="x", nope=1)


def test_claim_requires_segment_and_bounds():
    with pytest.raises(ValidationError):
        ExtractedClaim(document_id="d", run_id="r", statement="s", claim_type="finding",
                       supporting_segment_ids=[], criticality=0.5, created_by_event_id="e")
    with pytest.raises(ValidationError):
        ExtractedClaim(document_id="d", run_id="r", statement="s", claim_type="finding",
                       supporting_segment_ids=["seg_1"], criticality=1.5, created_by_event_id="e")


def test_validate_assignment_blocks_silent_mutation():
    q = SubQuestion(run_id="r", target_claim_ids=["c"], question_text="?", inquiry_kind="conceptual",
                    priority=0.5, created_by_event_id="e")
    with pytest.raises(ValidationError):
        q.priority = 2.0


def test_belief_masses_must_sum_to_one():
    base = dict(run_id="r", step=0, question_id="q", claim_ids=["c"], verdict_status="supported",
                conclusion_summary="x", prior_confidence=0.5, posterior_confidence=0.6,
                created_by_event_id="e")
    VerificationAssessment(**base, belief_mass={"support": 0.5, "contradict": 0.2, "uncertain": 0.3, "conflict_k": 0.1})
    with pytest.raises(ValidationError):
        VerificationAssessment(**base, belief_mass={"support": 0.5, "contradict": 0.2, "uncertain": 0.5})


def test_judgement_probabilities_must_sum_to_one():
    EvidenceJudgement(evidence_id="e", scope_match="full", scope_notes="", p_support=0.6, p_contradict=0.1, p_uncertain=0.3)
    with pytest.raises(ValidationError):
        EvidenceJudgement(evidence_id="e", scope_match="full", scope_notes="", p_support=0.6, p_contradict=0.6, p_uncertain=0.3)
