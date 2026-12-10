import numpy as np

from culsans_research.adapters.llm.mock import HashEmbedder
from culsans_research.adapters.sources.corpus import ExternalCorpusUnavailableError
from culsans_research.adapters.vector.memory import InMemoryNumpyIndex
from culsans_research.bibliography.cited_work_source import CitedWorkSource
from culsans_research.domain.state import Budget
from culsans_research.math_core.bandits import ThompsonBandit
from culsans_research.orchestration.engine import CulsansEngine
from tests.integration.fakes import DOC, FakeCitedProvider, FakeLookup, build_llm


class EmptySource:
    source_id = "academic_corpus"

    def __init__(self):
        self.calls = 0

    async def fetch_candidates(self, query, filters, top_k=30):
        self.calls += 1
        return []


class DownSource(EmptySource):
    async def fetch_candidates(self, query, filters, top_k=30):
        self.calls += 1
        raise ExternalCorpusUnavailableError("openalex y semantic scholar caidos")


def engine(src, seed=0, **kw):
    return CulsansEngine(
        llm=build_llm(), embedder=HashEmbedder(), index=InMemoryNumpyIndex(),
        bandit=ThompsonBandit(np.random.default_rng(seed), gamma=0.93),
        external_sources={"cited_work_fulltext": CitedWorkSource(FakeCitedProvider()), "academic_corpus": src},
        lookup=FakeLookup(), budget=Budget(max_steps=14), **kw)


async def test_zero_candidates_switch_arm_without_consuming_a_step():
    src = EmptySource()
    state, verdict, tracer = await engine(src).run(DOC, "p.md", "markdown", run_id="r_empty")
    assert src.calls >= 2  # consulta original + relajada (3 terminos IDF)
    zero = [d for d in state.routing_decisions.values() if d.selected_source_id == "academic_corpus"]
    assert zero and all(d.reward_assigned == 0.0 for d in zero)
    assert any(e.status == "warning" for e in tracer.events)
    # el cambio inmediato de brazo no cuenta como paso: hay mas decisiones de ruteo que pasos
    assert len(state.routing_decisions) > state.step


async def test_unavailable_external_corpus_degrades_and_caps_label():
    src = DownSource()
    state, verdict, _ = await engine(src).run(DOC, "p.md", "markdown", run_id="r_down")
    assert state.metadata["external_unavailable"] is True
    assert src.calls <= 2  # el brazo se deshabilita tras la primera caida (+1 reintento relajado)
    assert any("no disponible" in n.lower() or "externo" in n.lower() for n in verdict.critic_notes)


async def test_internal_only_never_touches_external_sources():
    src = EmptySource()
    state, verdict, _ = await engine(src, internal_only=True).run(DOC, "p.md", "markdown", run_id="r_int")
    assert src.calls == 0 and not any(d.selected_source_id in ("academic_corpus", "cited_work_fulltext")
                                      for d in state.routing_decisions.values())
    assert verdict.overall_verdict_label in ("inconclusive", "major_contradictions_or_gaps")


async def test_dataset_tables_arm_disabled_without_tables_and_enabled_with_them():
    state, _, _ = await engine(EmptySource()).run(DOC, "p.md", "markdown", run_id="r_nt")
    assert "dataset_tables" not in {d.selected_source_id for d in state.routing_decisions.values()}
    doc = DOC.replace("## Metodos", "## Metodos\n\n| grupo | N |\n| tratado | 120 |\n| control | 80 |\n")
    state2, _, _ = await engine(EmptySource()).run(doc, "p.md", "markdown", run_id="r_t")
    assert any(s.content_type == "table" for s in state2.segments.values())


async def test_cost_ceiling_stops_with_closing_reserve_and_reports_cost():
    eng = CulsansEngine(
        llm=build_llm(), embedder=HashEmbedder(), index=InMemoryNumpyIndex(),
        bandit=ThompsonBandit(np.random.default_rng(0), gamma=0.93),
        external_sources={"cited_work_fulltext": CitedWorkSource(FakeCitedProvider())}, lookup=FakeLookup(),
        budget=Budget(max_steps=14, max_cost_usd=0.003))
    state, verdict, _ = await eng.run(DOC, "p.md", "markdown", run_id="r_cost")
    assert state.cost_usd > 0 and verdict.audit_trail_summary["cost_usd"] > 0
    assert verdict.audit_trail_summary["max_cost_usd"] == 0.003
    assert verdict.stopping_decision["reason"] in ("hard_budget", "premature_starvation")
    assert state.step < 14  # el techo de coste (con reserva del 20%) detuvo el bucle antes de agotar los pasos
    assert verdict.overall_verdict_label in ("major_contradictions_or_gaps", "inconclusive", "promising_with_caveats")


async def test_verdict_prompt_gets_bibliography_summary_and_marks_unevaluated_claims():
    eng = CulsansEngine(
        llm=build_llm(), embedder=HashEmbedder(), index=InMemoryNumpyIndex(),
        bandit=ThompsonBandit(np.random.default_rng(0), gamma=0.93),
        external_sources={"cited_work_fulltext": CitedWorkSource(FakeCitedProvider())}, lookup=FakeLookup(),
        budget=Budget(max_steps=1))  # 1 paso: casi todo queda sin evaluar
    state, verdict, _ = await eng.run(DOC, "p.md", "markdown", run_id="r_bib")
    user = [c for c in eng.llm.calls if c["task"] == "verdict_synthesizer_critic_v1"][-1]["user"]
    assert '"references_extracted": 3' in user and "NO afirmes que faltan referencias" in user
    assert '"por_estado_de_existencia"' in user and '"referencias_mas_relevantes"' in user
    assert '"status": "no_evaluada"' in user  # nunca evaluada != insufficient_evidence
    assert any(ce.status == "unverified" for ce in verdict.claim_evaluations)  # el enum se respeta en la salida
    from culsans_research.reporting import render_report_md

    assert "no_evaluada" in render_report_md(verdict, None, state, include_dag=False)


async def test_citation_step_batches_up_to_three_pending_refs():
    from culsans_research.agents.verifier_synthesizer import MAX_CITATIONS_PER_STEP

    assert MAX_CITATIONS_PER_STEP == 3
    state, verdict, _ = await engine(EmptySource()).run(DOC, "p.md", "markdown", run_id="r_batch")
    checked = [a for a in verdict.bibliography_audit if a.attribution_fidelity != "not_checked"]
    assert checked  # la fidelidad se comprueba en el bucle
    for q in state.subquestions.values():
        assert q.attempts <= q.max_attempts


async def test_trace_reports_time_per_step():
    state, _, tracer = await engine(EmptySource()).run(DOC, "p.md", "markdown", run_id="r_time")
    steps = [e for e in tracer.events if e.substage == "step_timing"]
    assert steps and all("step_seconds" in e.metrics and "step_tokens" in e.metrics for e in steps)
    assert len(steps) == state.step
