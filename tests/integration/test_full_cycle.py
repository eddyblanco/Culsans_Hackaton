import numpy as np
import pytest

from culsans_research.adapters.llm.mock import HashEmbedder
from culsans_research.adapters.vector.memory import InMemoryNumpyIndex
from culsans_research.bibliography.cited_work_source import CitedWorkSource
from culsans_research.domain.state import Budget
from culsans_research.math_core.bandits import ThompsonBandit
from culsans_research.orchestration.engine import CulsansEngine
from culsans_research.tracing import event_precedes, validate_trace_dag
from tests.integration.fakes import DOC, FakeCitedProvider, FakeLookup, build_llm


def make_engine(llm=None, budget=None, access="full_text", seed=0, embedder=None):
    return CulsansEngine(
        llm=llm or build_llm(), embedder=embedder or HashEmbedder(), index=InMemoryNumpyIndex(),
        bandit=ThompsonBandit(np.random.default_rng(seed), gamma=0.93),
        external_sources={"cited_work_fulltext": CitedWorkSource(FakeCitedProvider(access))},
        lookup=FakeLookup(), budget=budget or Budget(max_steps=14),
    )


@pytest.fixture
async def run():
    return await make_engine().run(DOC, "paper.md", "markdown", run_id="run_test")


async def test_detects_internal_inconsistency_and_bibliography_problems(run):
    state, verdict, tracer = run
    scopes = {(c.scope, c.severity) for c in verdict.contradictions}
    assert ("internal_inconsistency", "high") in scopes  # Resumen N=120 vs Tabla N=200
    assert ("external_conflict", "critical") in scopes  # cita fantasma
    assert ("method_vs_claim", "medium") in scopes
    assert {k: verdict.bibliography_metrics[k] for k in
            ("ghost_citations_count", "retracted_citations_count", "misrepresented_citations_count")} == {
        "ghost_citations_count": 1, "retracted_citations_count": 1, "misrepresented_citations_count": 1,
    }
    # el LLM propuso "solid_and_consistent": las reglas deterministas lo suben de severidad
    assert verdict.overall_verdict_label == "major_contradictions_or_gaps"
    assert any("Etiqueta ajustada" in n for n in verdict.critic_notes)
    assert 0.0 <= verdict.overall_confidence <= 1.0


async def test_trace_dag_invariants(run):
    state, verdict, tracer = run
    validate_trace_dag(tracer.events)
    by_id = {e.event_id: e for e in tracer.events}
    # 1. la unica raiz es ingestion
    assert [e.agent for e in tracer.events if e.caused_by_event_id is None] == ["ingestion"]
    # 2. todo id del dictamen existe y su evento creador precede causalmente a la sintesis final
    final = verdict.created_by_event_id
    refs = set()
    for ce in verdict.claim_evaluations:
        refs |= set(ce.supporting_segment_ids + ce.supporting_evidence_ids + ce.contradiction_ids)
    known = state.known_ids()
    assert refs <= known
    creators = {}
    for table in (state.segments, state.evidence, state.contradictions):
        for rid, ent in table.items():
            creators[rid] = getattr(ent, "created_by_event_id", None)
    for r in refs:
        c = creators.get(r)
        if c:  # los segmentos nacen de la ingesta (sin created_by_event_id propio)
            assert c in by_id and (c == final or event_precedes(tracer.events, c, final))
    # 3. ninguna SubQuestion antes del perfil
    profile_ev = state.profile.created_by_event_id
    for q in state.subquestions.values():
        assert event_precedes(tracer.events, profile_ev, q.created_by_event_id)
    # 4. todas las entidades con created_by_event_id resuelven en trace_events (sin huerfanos)
    for table in (state.claims, state.subquestions, state.routing_decisions, state.evidence, state.contradictions,
                  state.assessments, state.references, state.citation_audits):
        for ent in table.values():
            assert ent.created_by_event_id in by_id, ent
    assert verdict.created_by_event_id in by_id
    assert state.profile.created_by_event_id in by_id


async def test_loop_closed_reward_and_budget(run):
    state, verdict, tracer = run
    rewards = [d.reward_assigned for d in state.routing_decisions.values()]
    assert rewards and all(r is not None and 0.0 <= r <= 1.0 for r in rewards)
    assert state.step <= state.budget.max_steps
    assert verdict.stopping_decision["reason"] in {"hard_budget", "critical_coverage", "novelty_decay", "premature_starvation"}
    assert all(q.attempts <= q.max_attempts for q in state.subquestions.values())
    # la novedad cae a medida que la memoria se llena
    novs = state.round_novelty
    assert novs[0] >= novs[-1] or len(novs) == 1


async def test_citation_audit_levels(run):
    state, verdict, _ = run
    by_status = {a.resolution_status for a in verdict.bibliography_audit}
    assert by_status == {"resolved_exact", "unresolved_ghost"}
    assert {a.integrity_status for a in verdict.bibliography_audit} >= {"retracted"}
    mis = [a for a in verdict.bibliography_audit if a.attribution_fidelity == "misrepresented_contradicts"]
    assert len(mis) == 1 and mis[0].content_access_level == "full_text"


async def test_abstract_only_never_accuses_misrepresentation():
    # El LLM (simulado) intenta acusar tergiversacion con solo abstract: el codigo lo degrada a paywall
    state, verdict, _ = await make_engine(access="abstract_only").run(DOC, "paper.md", "markdown", run_id="run_abs")
    assert verdict.bibliography_metrics["misrepresented_citations_count"] == 0
    assert any(a.attribution_fidelity == "unverifiable_paywall" for a in verdict.bibliography_audit)
    assert any("abstract_only" in n for n in verdict.critic_notes)


async def test_scope_mismatch_discards_llm_contradiction():
    llm = build_llm(scope_match="mismatch")
    state, verdict, _ = await make_engine(llm=llm).run(DOC, "paper.md", "markdown", run_id="run_mis")
    assert not [c for c in verdict.contradictions if c.scope == "internal_inconsistency"]


async def test_hard_budget_stops_immediately():
    state, verdict, tracer = await make_engine(budget=Budget(max_steps=1)).run(DOC, "paper.md", "markdown", run_id="run_b")
    assert state.step == 1
    # B5.3: presupuesto agotado con gasto < $0.25 y criticas sin cobertura => inanicion prematura
    assert verdict.stopping_decision["reason"] == "premature_starvation"
    assert verdict.audit_complete is False
    assert any("inanicion" in n for n in verdict.critic_notes)
    validate_trace_dag(tracer.events)


async def test_reproducible_with_fixed_seed():
    a = await make_engine(seed=3).run(DOC, "paper.md", "markdown", run_id="r1")
    b = await make_engine(seed=3).run(DOC, "paper.md", "markdown", run_id="r2")
    assert [d.selected_source_id for d in a[0].routing_decisions.values()] == [d.selected_source_id for d in b[0].routing_decisions.values()]
    assert a[1].overall_verdict_label == b[1].overall_verdict_label
    assert len(a[2].events) == len(b[2].events)
