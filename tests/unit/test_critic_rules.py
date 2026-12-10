"""v3.1 A4: metricas de cobertura y reglas deterministas del Critico (una prueba por regla + caso arXiv:2012.13427)."""

import pytest

from culsans_research.agents.critic_rules import RuleInputs, apply_critic_rules, compute_metrics, rule_inputs
from culsans_research.domain.schemas import (
    CitationAuditRecord,
    ContradictionRecord,
    ExtractedClaim,
    ReferenceEntry,
)
from culsans_research.domain.state import ResearchRunState
from culsans_research.pricing import cost_usd, price_for

BASE = dict(critical_claim_coverage=0.9, all_critical_supported=True, bibliography_verification_sufficient=True)


def R(**kw):
    return RuleInputs(**{**BASE, **kw})


def test_rule1_low_coverage_forces_inconclusive_and_caps_confidence():
    r = apply_critic_rules("solid_and_consistent", 0.9, R(critical_claim_coverage=0.49, all_critical_supported=False))
    assert r.label == "inconclusive" and r.confidence == 0.35 and "regla 1" in r.fired[0]
    # con confianza ya baja no se sube
    assert apply_critic_rules("promising_with_caveats", 0.2, R(critical_claim_coverage=0.1)).confidence == 0.2
    # defecto critico (contradiccion interna severa / fantasma academica): regla 2, nunca se suaviza
    for kw in ({"internal_severe": True}, {"academic_ghost": True}):
        assert apply_critic_rules("promising_with_caveats", 0.9, R(critical_claim_coverage=0.2, **kw)).label == "major_contradictions_or_gaps"
    # cita retractada no usada como apoyo con cobertura baja: regla 1 incondicional (nunca "promising")
    assert apply_critic_rules("promising_with_caveats", 0.9, R(critical_claim_coverage=0.2, retracted_any=True)).label == "inconclusive"


@pytest.mark.parametrize("kw", [
    {"critical_contradicted": True}, {"retracted_as_support": True}, {"bad_citation_linked": True}, {"internal_severe": True},
])
def test_rule2_critical_defect_forces_major_and_beats_rule1(kw):
    r = apply_critic_rules("solid_and_consistent", 0.9, R(**kw))
    assert r.label == "major_contradictions_or_gaps"
    low = apply_critic_rules("solid_and_consistent", 0.9, R(critical_claim_coverage=0.1, **kw))
    assert low.label == "major_contradictions_or_gaps"  # precedencia 2 > 1


def test_rule3_solid_requires_all_conditions():
    assert apply_critic_rules("solid_and_consistent", 0.9, R()).label == "solid_and_consistent"
    for kw in ({"critical_claim_coverage": 0.79}, {"all_critical_supported": False}, {"any_severe_contradiction": True},
               {"bibliography_verification_sufficient": False}):
        r = apply_critic_rules("solid_and_consistent", 0.9, R(**kw))
        assert r.label == "promising_with_caveats", kw


def test_rule4_mid_coverage_without_defect_is_promising():
    assert apply_critic_rules("major_contradictions_or_gaps", 0.6, R(critical_claim_coverage=0.5, all_critical_supported=False)).label == "promising_with_caveats"
    assert apply_critic_rules("inconclusive", 0.6, R(critical_claim_coverage=0.5)).label == "promising_with_caveats"
    # con cobertura < 0.50 y rule1 inhibida (fantasma academica), el LLM propone y no se fuerza promising
    r = apply_critic_rules("major_contradictions_or_gaps", 0.6, R(critical_claim_coverage=0.3, academic_ghost=True))
    assert r.label == "major_contradictions_or_gaps"


# ---------------------------------------------------------------- caso arXiv:2012.13427
def _audit(rid, status, linked=(), **kw):
    return CitationAuditRecord(run_id="r", ref_id=rid, linked_claim_ids=list(linked), resolution_status=status,
                               matched_metadata_similarity=0.0, integrity_status="unknown",
                               content_access_level="unavailable", created_by_event_id="e", **kw)


def test_arxiv_2012_13427_gray_literature_with_low_coverage_is_inconclusive_not_major():
    st = ResearchRunState(run_id="r")
    claims = []
    for i in range(4):
        c = ExtractedClaim(document_id="d", run_id="r", statement=f"c{i}", claim_type="finding",
                           supporting_segment_ids=["s"], criticality=0.85, created_by_event_id="e")
        st.claims[c.claim_id] = c
        claims.append(c)
    claims[0].verification_status = "partially_supported"  # 1/4 criticas cubiertas
    claims[0].evaluated_with_evidence_steps = 1
    for i in range(15):  # muchas referencias grises (estandares, badging, repos) que NO son fantasmas
        ref = ReferenceEntry(document_id="d", run_id="r", raw_citation_text=f"[{i}] gray", created_by_event_id="e")
        st.references[ref.ref_id] = ref
        status = "unindexed_gray_literature" if i % 2 else "unverified_gray_source"
        a = _audit(ref.ref_id, status, linked=[claims[1].claim_id], severity="low" if i % 2 else "medium")
        st.citation_audits[a.citation_audit_id] = a
    m = compute_metrics(st)
    assert m.critical_claim_coverage == 0.25 and not m.audit_complete
    ri = rule_inputs(st, m)
    assert not ri.bad_citation_linked and not ri.academic_ghost
    out = apply_critic_rules("major_contradictions_or_gaps", 0.8, ri)  # el LLM sobre-reaccionaba ante las "fantasma"
    assert out.label == "inconclusive" and out.confidence <= 0.35


def test_real_academic_ghost_linked_to_claim_is_major():
    st = ResearchRunState(run_id="r")
    c = ExtractedClaim(document_id="d", run_id="r", statement="x", claim_type="finding", supporting_segment_ids=["s"],
                       criticality=0.7, created_by_event_id="e")
    st.claims[c.claim_id] = c
    a = _audit("ref1", "unresolved_ghost", linked=[c.claim_id], severity="critical")
    st.citation_audits[a.citation_audit_id] = a
    m = compute_metrics(st)
    assert apply_critic_rules("promising_with_caveats", 0.5, rule_inputs(st, m)).label == "major_contradictions_or_gaps"


def test_metrics_and_audit_complete_conditions():
    st = ResearchRunState(run_id="r")
    mk = lambda crit, status, steps: _claim(st, crit, status, steps)
    mk(0.9, "supported", 1)
    mk(0.9, "contradicted", 1)
    mk(0.9, "insufficient_evidence", 0)
    mk(0.3, "partially_supported", 1)
    m = compute_metrics(st)
    assert m.claim_verification_coverage == 0.75 and m.critical_claim_coverage == pytest.approx(2 / 3)
    assert m.audit_complete is False  # solo 2/3 de criticas evaluadas y sin contraste externo
    assert m.external_contrast_ratio == 0.0


def _claim(st, crit, status, steps):
    c = ExtractedClaim(document_id="d", run_id="r", statement="x", claim_type="finding", supporting_segment_ids=["s"],
                       criticality=crit, created_by_event_id="e")
    c.verification_status, c.evaluated_with_evidence_steps = status, steps
    st.claims[c.claim_id] = c
    return c


def test_bibliography_sufficiency_thresholds():
    st = ResearchRunState(run_id="r")
    hi = _claim(st, 0.9, "supported", 1)
    for i in range(10):
        ref = ReferenceEntry(document_id="d", run_id="r", raw_citation_text="x", created_by_event_id="e")
        st.references[ref.ref_id] = ref
        res = "resolved_exact" if i < 7 else "unverified_gray_source"  # 70% resueltas
        a = _audit(ref.ref_id, res, linked=[hi.claim_id] if i < 2 else [], attribution_fidelity="faithful" if i == 0 else "not_checked")
        st.citation_audits[a.citation_audit_id] = a
    assert compute_metrics(st).bibliography_verification_sufficient is True  # 70% y 1/2 = 50% con fidelidad
    # 6/10 resueltas < 70% -> insuficiente
    first = next(iter(st.citation_audits.values()))
    st.citation_audits[first.citation_audit_id] = first.model_copy(update={"resolution_status": "unverified_gray_source"})
    assert compute_metrics(st).bibliography_verification_sufficient is False


def test_pricing_single_yaml_sonnet_5_5_and_generic_sonnet():
    assert price_for("anthropic/claude-sonnet-5-5") == (2.0, 10.0)  # verificado 2026-12-08
    assert price_for("anthropic/claude-sonnet-4-5") == (3.0, 15.0)
    assert price_for("unknown-model") == (3.0, 15.0)  # por defecto
    assert price_for("ollama/llama3") == (0.0, 0.0)
    assert cost_usd("claude-sonnet", 1_000_000, 1_000_000) == pytest.approx(18.0)


def test_contradiction_import_used():
    assert ContradictionRecord  # el modulo se importa para construir estados en pruebas de integracion
