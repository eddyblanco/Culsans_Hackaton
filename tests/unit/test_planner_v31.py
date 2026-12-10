"""v3.1 A2: matriz de priors, subpreguntas deterministas, cuota de citas, bono de exploracion."""

import numpy as np

from culsans_research.agents.planner_router import PlannerRouterAgent, kinds_for
from culsans_research.domain.schemas import ExtractedClaim, RawDocumentInput
from culsans_research.domain.state import ResearchRunState
from culsans_research.math_core.bandits import ThompsonBandit
from culsans_research.math_core.priors import INQUIRY_SOURCE_PRIORS, allowed_sources, bandit_priors
from culsans_research.orchestration.rewards import RewardConfig
from culsans_research.tracing import TraceRecorder

ALL = ["document_segments", "dataset_tables", "cited_work_fulltext", "academic_corpus", "web_search"]


def claim(t, crit, cid=None):
    return ExtractedClaim(document_id="d", run_id="r", statement=f"s-{t}", claim_type=t,
                          supporting_segment_ids=["seg_x"], criticality=crit, created_by_event_id="e")


def test_prior_matrix_forbids_circular_sources():
    assert allowed_sources("internal_consistency", ALL) == ["document_segments", "dataset_tables"]
    assert allowed_sources("data_check", ALL) == ["document_segments", "dataset_tables"]
    assert "document_segments" not in allowed_sources("literature_validation", ALL)  # anti-circularidad
    assert "dataset_tables" not in allowed_sources("literature_validation", ALL)
    assert "cited_work_fulltext" not in allowed_sources("method_rigor", ALL)
    assert allowed_sources("citation_verification", ALL) == ["cited_work_fulltext"]
    assert INQUIRY_SOURCE_PRIORS["internal_consistency"]["document_segments"] == (5, 1)
    assert INQUIRY_SOURCE_PRIORS["citation_verification"]["cited_work_fulltext"] == (6, 1)
    assert bandit_priors()[("method_rigor", "academic_corpus")] == (4.0, 1.0)
    assert ("internal_consistency", "web_search") not in bandit_priors()


def test_subquestion_generation_rules_and_caps():
    # critica (>=0.75): max 2; no critica: 1
    assert kinds_for(claim("finding", 0.9), False) == ["internal_consistency", "literature_validation"]
    assert kinds_for(claim("finding", 0.5), False) == ["internal_consistency"]
    assert kinds_for(claim("hypothesis", 0.8), False) == ["internal_consistency", "literature_validation"]
    assert kinds_for(claim("metric_or_value", 0.9), False, has_tables=True) == ["data_check", "internal_consistency"]
    assert kinds_for(claim("metric_or_value", 0.5), False, has_tables=True) == ["internal_consistency"]
    assert kinds_for(claim("metric_or_value", 0.9), False) == ["internal_consistency"]  # sin tablas
    assert kinds_for(claim("methodological_assumption", 0.9), False) == ["method_rigor"]
    assert kinds_for(claim("implication", 0.9), False) == ["method_rigor"]
    assert kinds_for(claim("citation_attribution", 0.3), False) == ["citation_verification"]
    # cualquier claim con citas y criticidad >= 0.65 -> 1 citation_verification (cuenta dentro del tope)
    assert kinds_for(claim("finding", 0.9), True, has_tables=False) == ["citation_verification", "internal_consistency"]
    assert kinds_for(claim("finding", 0.7), True) == ["citation_verification"]
    assert kinds_for(claim("finding", 0.6), True) == ["internal_consistency"]  # cita pero criticidad < 0.65


def _state():
    tr = TraceRecorder("r")
    with tr.span("ingestion", "root", "read"):
        pass
    st = ResearchRunState(run_id="r", document=RawDocumentInput(run_id="r", source_uri_or_filename="x", raw_format="markdown", content_hash="h"))
    st.last_stage_event_id = tr.last_event_id
    return tr, st


def test_citation_quota_one_in_four():
    tr, st = _state()
    for i in range(6):
        c = claim("finding", 0.9)
        st.claims[c.claim_id] = c
    cit = claim("citation_attribution", 0.2)  # prioridad baja: sin cuota nunca saldria antes
    st.claims[cit.claim_id] = cit
    pl = PlannerRouterAgent(tr, ThompsonBandit(np.random.default_rng(0)), ["document_segments", "academic_corpus", "cited_work_fulltext"])
    pl.decompose(st)
    kinds = []
    for _ in range(4):
        q, _d = pl.select(st)
        kinds.append(q.inquiry_kind)
    assert kinds[:3].count("citation_verification") == 0 and kinds[3] == "citation_verification"


def test_exploration_bonus_on_unpulled_arms_only_until_first_pull():
    b = ThompsonBandit(np.random.default_rng(0), priors=bandit_priors())
    ctx = {"inquiry_kind": "literature_validation"}
    arm, scores = b.select_arm(["academic_corpus", "web_search"], ctx)
    assert all(v > 0.5 for v in scores.values())  # ambos sin jugadas: +0.50
    b.update("academic_corpus", 0.5, ctx)
    _, scores2 = b.select_arm(["academic_corpus", "web_search"], ctx)
    assert scores2["web_search"] > 0.5  # sigue sin jugar -> conserva el bono
    assert b.total_pulls == {"academic_corpus": 1}


def test_reward_normalizers_v31():
    cfg = RewardConfig()
    assert cfg.max_latency_ms == 12_000 and cfg.max_tokens == 12_000


def _planner_state_with_citations(n_claims=6, with_unchecked=True):
    from culsans_research.domain.schemas import CitationAuditRecord

    tr, st = _state()
    for _ in range(n_claims):
        c = claim("finding", 0.9)
        st.claims[c.claim_id] = c
    cit = claim("citation_attribution", 0.7)
    st.claims[cit.claim_id] = cit
    st.citation_audits["a1"] = CitationAuditRecord(
        run_id="r", ref_id="ref_1", linked_claim_ids=[cit.claim_id], resolution_status="resolved_exact",
        matched_metadata_similarity=1.0, integrity_status="clean", content_access_level="full_text",
        attribution_fidelity="not_checked" if with_unchecked else "faithful", created_by_event_id="e",
        canonical_doi_or_id="10.1/x")
    st.metadata["claim_refs"] = {cit.claim_id: ["ref_1"]}
    pl = PlannerRouterAgent(tr, ThompsonBandit(np.random.default_rng(0)),
                            ["document_segments", "academic_corpus", "cited_work_fulltext"])
    pl.decompose(st)
    return pl, st


def test_citation_quota_is_one_in_three_while_unchecked_citations_remain():
    pl, st = _planner_state_with_citations(with_unchecked=True)
    kinds = [pl.select(st)[0].inquiry_kind for _ in range(3)]
    assert kinds[:2].count("citation_verification") == 0 and kinds[2] == "citation_verification"


def test_citation_quota_stays_one_in_four_when_all_citations_are_checked():
    pl, st = _planner_state_with_citations(with_unchecked=False)
    kinds = [pl.select(st)[0].inquiry_kind for _ in range(4)]
    assert kinds[:3].count("citation_verification") == 0 and kinds[3] == "citation_verification"


def test_unchecked_detection_requires_criticality_065_or_more():
    from culsans_research.domain.schemas import CitationAuditRecord

    pl, st = _planner_state_with_citations(with_unchecked=True)
    assert pl._unchecked_citations(st)
    low = next(c for c in st.claims.values() if c.claim_type == "citation_attribution")
    low.criticality = 0.5
    assert not pl._unchecked_citations(st)
    assert CitationAuditRecord


async def test_verifier_checks_up_to_three_pending_references_in_one_step():
    import re

    from culsans_research.adapters.llm.mock import DeterministicMockLLM
    from culsans_research.agents.verifier_synthesizer import VerifierSynthesizerAgent
    from culsans_research.domain.schemas import CitationAuditRecord, EvidenceItem, ReferenceEntry, SubQuestion

    tr, st = _state()
    cl = claim("citation_attribution", 0.9)
    st.claims[cl.claim_id] = cl
    refs, evs = [], []
    for i in range(4):  # 4 referencias ligadas: el lote procesa 3
        r = ReferenceEntry(document_id="d", run_id="r", raw_citation_text=f"[{i}] ref {i}", created_by_event_id="e")
        st.references[r.ref_id] = r
        st.citation_audits[f"a{i}"] = CitationAuditRecord(
            run_id="r", ref_id=r.ref_id, linked_claim_ids=[cl.claim_id], resolution_status="resolved_exact",
            canonical_doi_or_id=f"10.1000/doc{i}", matched_metadata_similarity=1.0, integrity_status="clean",
            content_access_level="full_text", created_by_event_id="e")
        refs.append(r.ref_id)
        evs.append(EvidenceItem(run_id="r", step=0, question_id="q", source_id="cited_work_fulltext", origin_scope="external_source",
                                locator=f"10.1000/doc{i}#p0", content=f"pasaje {i}", relevance_score=0.8, credibility_score=0.7,
                                novelty_score=1.0, source_document_key=f"10.1000/doc{i}", access_level="full_text",
                                created_by_event_id="e"))
    st.metadata["claim_refs"] = {cl.claim_id: refs}
    q = SubQuestion(run_id="r", question_id="q", target_claim_ids=[cl.claim_id], question_text="?", inquiry_kind="citation_verification",
                    priority=0.9, created_by_event_id="e", attempts=1)
    st.subquestions[q.question_id] = q

    def fidelity(system, user):
        ref = re.search(r"REFERENCIA: (ref_\w+)", user).group(1)
        evid = re.findall(r"\[(ev_\w+)\]", user)
        return {"ref_id": ref, "claim_id": cl.claim_id, "attribution_fidelity": "faithful", "cited_passage_evidence_ids": evid,
                "p_support": 0.8, "p_contradict": 0.0, "p_uncertain": 0.2, "rationale": "ok"}

    llm = DeterministicMockLLM({"citation_fidelity_v1": fidelity})
    await VerifierSynthesizerAgent(tr, llm).verify(st, q, evs[:4])
    checked = [a for a in st.citation_audits.values() if a.attribution_fidelity != "not_checked"]
    assert len(llm.calls) == 3 and len(checked) == 3  # lote de 3 en un solo paso
    assert q.status == "pending"  # queda 1 referencia sin comprobar y quedan intentos: se vuelve a despachar


def test_gray_literature_citation_without_canonical_id_does_not_create_citation_verification():
    from culsans_research.domain.schemas import CitationAuditRecord

    tr, st = _state()
    cit = claim("citation_attribution", 0.7)
    st.claims[cit.claim_id] = cit
    st.citation_audits["a1"] = CitationAuditRecord(
        run_id="r", ref_id="ref_1", linked_claim_ids=[cit.claim_id], resolution_status="unindexed_gray_literature",
        matched_metadata_similarity=0.0, integrity_status="clean", content_access_level="unavailable",
        attribution_fidelity="not_checked", created_by_event_id="e")
    st.metadata["claim_refs"] = {cit.claim_id: ["ref_1"]}
    pl = PlannerRouterAgent(tr, ThompsonBandit(np.random.default_rng(0)),
                            ["document_segments", "academic_corpus", "cited_work_fulltext"])
    kinds = {q.inquiry_kind for q in pl.decompose(st)}
    assert "citation_verification" not in kinds and "literature_validation" in kinds
