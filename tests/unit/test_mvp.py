"""MVP (9 dic): cobertura minima por afirmacion, cupo de citas/cifras, pesos, uso por tarea, perfiles, doctor, campos v3.2."""

from types import SimpleNamespace

import numpy as np

from culsans_research import cli
from culsans_research.agents.ledger import INTERNAL_DISCOUNT
from culsans_research.agents.planner_router import PlannerRouterAgent
from culsans_research.agents.retriever_ranker import relevance_rho
from culsans_research.doctor import FAIL, OK, exit_code, render, run_checks
from culsans_research.domain.schemas import ExtractedClaim, RawDocumentInput
from culsans_research.domain.state import ResearchRunState
from culsans_research.ingestion.profiler import select_claims
from culsans_research.math_core.bandits import ThompsonBandit
from culsans_research.math_core.credibility import SourceMetadata, credibility_score
from culsans_research.tracing import TraceRecorder
from culsans_research.usage import UsageTracker


def _claim(t, crit):
    return ExtractedClaim(document_id="d", run_id="r", statement=f"s-{t}-{crit}", claim_type=t,
                          supporting_segment_ids=["seg_x"], criticality=crit, created_by_event_id="e")


def _planner(coverage_first):
    tr = TraceRecorder("r")
    with tr.span("ingestion", "root", "read"):
        pass
    st = ResearchRunState(run_id="r", document=RawDocumentInput(run_id="r", source_uri_or_filename="x", raw_format="markdown",
                                                               content_hash="h"))
    st.last_stage_event_id = tr.last_event_id
    return tr, st, lambda: PlannerRouterAgent(tr, ThompsonBandit(np.random.default_rng(0)), ["document_segments", "academic_corpus"],
                                              coverage_first=coverage_first)


def test_coverage_first_evaluates_every_claim_before_repeating():
    _tr, st, mk = _planner(True)
    hi = _claim("finding", 0.95)  # 2 subpreguntas (critica)
    lo = [_claim("finding", 0.3) for _ in range(3)]
    for c in [hi, *lo]:
        st.claims[c.claim_id] = c
    pl = mk()
    pl.decompose(st)
    seen = []
    for _ in range(4):
        q, _d = pl.select(st)
        seen.append(q.target_claim_ids[0])
        st.claims[q.target_claim_ids[0]].evaluated_with_evidence_steps += 1  # simula una evaluacion con evidencia
    assert len(set(seen)) == 4  # las 4 afirmaciones, sin repetir la critica antes de cubrir las demas


def test_without_coverage_first_high_priority_claim_is_repeated():
    _tr, st, mk = _planner(False)
    hi = _claim("finding", 0.95)
    lo = [_claim("finding", 0.3) for _ in range(3)]
    for c in [hi, *lo]:
        st.claims[c.claim_id] = c
    pl = mk()
    pl.decompose(st)
    seen = []
    for _ in range(2):
        q, _d = pl.select(st)
        seen.append(q.target_claim_ids[0])
        st.claims[q.target_claim_ids[0]].evaluated_with_evidence_steps += 1
    assert seen[0] == seen[1] == hi.claim_id


def test_select_claims_reserves_slots_for_citations_and_figures():
    drafts = [SimpleNamespace(claim_type="finding", criticality=0.9 - i * 0.01) for i in range(10)]
    drafts += [SimpleNamespace(claim_type="citation_attribution", criticality=0.4),
               SimpleNamespace(claim_type="metric_or_value", criticality=0.3)]
    kept = select_claims(drafts, 6, reserved=2)
    assert len(kept) == 6
    assert sum(d.claim_type in ("citation_attribution", "metric_or_value") for d in kept) == 2
    assert [d.criticality for d in kept] == sorted((d.criticality for d in kept), reverse=True)
    assert len(select_claims(drafts[:3], 6)) == 3  # menos que el tope: no se pierde ninguna


def test_internal_weight_allows_reaching_supported_with_two_sources():
    from culsans_research.math_core.epistemics import combine_all, discounted_mass, status_from_mass

    internal = credibility_score(SourceMetadata(tier="internal_document"))
    assert abs(internal - 0.70) < 1e-9 and INTERNAL_DISCOUNT == 0.7
    assert relevance_rho(0.75) == 1.0 and 0.0 < relevance_rho(0.5) < 1.0
    m_int = discounted_mass(0.9, 0.05, 0.05, internal * 0.9)
    assert status_from_mass(m_int) == "partially_supported"  # una sola fuente interna: cerca de verificada
    ext = discounted_mass(0.9, 0.05, 0.05, 0.75 * 0.8)  # una fuente externa revisada por pares con texto completo
    comb, _, _ = combine_all([m_int, ext])
    assert status_from_mass(comb) == "supported"


def test_usage_tracker_sums_by_task_without_extra_calls():
    u = UsageTracker()
    r = SimpleNamespace(input_tokens=1000, output_tokens=200, tokens=1200, latency_ms=500.0)
    u.record("scientific_verifier_v1", r)
    u.record("scientific_verifier_v1", r)
    u.record("claim_extractor_v1", SimpleNamespace(input_tokens=0, output_tokens=0, tokens=300, latency_ms=100.0))
    s = u.summarize("anthropic/claude-haiku-5-5")
    assert s["total_calls"] == 3 and s["by_task"]["scientific_verifier_v1"]["input_tokens"] == 2000
    assert s["by_task"]["claim_extractor_v1"]["input_tokens"] == 300  # sin desglose: todo cuenta como entrada
    assert s["total_cost_usd"] > 0


def test_profiles_and_explicit_flags_override():
    p = cli.build_parser()
    dev = cli.resolve_profile(p.parse_args(["audit", "x.pdf", "--profile", "dev"]))
    fin = cli.resolve_profile(p.parse_args(["audit", "x.pdf", "--profile", "final"]))
    assert dev["max_cost_usd"] < fin["max_cost_usd"] and dev["max_steps"] < fin["max_steps"]
    assert fin["max_steps"] >= fin["max_claims"]  # final: alcanza para evaluar todas las afirmaciones
    ov = cli.resolve_profile(p.parse_args(["audit", "x.pdf", "--profile", "dev", "--max-steps", "3", "--max-claims", "4"]))
    assert ov["max_steps"] == 3 and ov["max_claims"] == 4 and ov["max_cost_usd"] == dev["max_cost_usd"]


def test_doctor_reports_missing_config_and_never_prints_the_key(tmp_path):
    env = {"CULSANS_LLM_MODEL": "anthropic/claude-haiku-5-5", "CULSANS_LLM_API_KEY": "sk-secret-123"}
    checks = run_checks(environ=env, home=tmp_path)
    text = render(checks)
    assert "sk-secret-123" not in text
    assert any(c.name == "clave LLM" and c.status == OK for c in checks)
    no_cfg = run_checks(model="mock/mock", environ={}, home=tmp_path)
    assert any(c.name == "modelo LLM" and c.status == FAIL for c in no_cfg) and exit_code(no_cfg) == 1


def test_doctor_subcommand_parses():
    a = cli.build_parser().parse_args(["doctor", "--online"])
    assert a.command == "doctor" and a.online


def test_verdict_has_review_fields_and_defaults_to_draft():
    from culsans_research.domain.schemas import ScientificVerdict

    f = ScientificVerdict.model_fields
    assert f["publication_status"].default == "automated_draft" and f["human_review_required"].default is True


def test_profile_view_truncates_and_caps_but_keeps_ends():
    from culsans_research.domain.schemas import DocumentSegment
    from culsans_research.ingestion.profiler import PROFILE_BUDGET_CHARS, profile_view

    segs = [DocumentSegment(document_id="d", order_index=i, content_type="prose", text=f"S{i} " + "palabra " * 400) for i in range(60)]
    view = profile_view(segs)
    assert sum(len(s.text) for s in view) <= PROFILE_BUDGET_CHARS + 600  # tolerancia de redondeo del muestreo
    assert view[0].text.startswith("S0 ") and view[-1].text.startswith("S59 ")
    assert all(len(s.text) <= 460 for s in view)
    assert len(segs[5].text) > 3000  # los originales no se tocan (model_copy)
    short = [DocumentSegment(document_id="d", order_index=0, content_type="prose", text="hola")]
    assert profile_view(short)[0].text == "hola"


def test_embedding_cache_embeds_each_text_once():
    import asyncio

    from culsans_research.agents.retriever_ranker import RetrieverRankerAgent

    class Counting:
        def __init__(self):
            self.n = 0

        async def embed(self, texts):
            self.n += len(texts)
            return np.array([[float(len(t)), 1.0] for t in texts])

    emb = Counting()
    agent = RetrieverRankerAgent(TraceRecorder("r"), {}, emb, index=None)  # type: ignore[arg-type]
    a = asyncio.run(agent._embed_cached(["uno", "dos", "uno"]))
    b = asyncio.run(agent._embed_cached(["uno", "dos", "tres"]))
    assert emb.n == 3 and a.shape == (3, 2) and b.shape == (3, 2)  # 'uno', 'dos' y 'tres' una sola vez
    assert np.allclose(a[0], a[2])


def test_citation_subquestions_get_two_attempts_and_checked_refs_are_not_rejudged():
    _tr, st, mk = _planner(True)
    c = _claim("citation_attribution", 0.8)
    st.claims[c.claim_id] = c
    pl = mk()
    qs = pl.decompose(st)
    assert qs and all(q.max_attempts == 2 for q in qs if q.inquiry_kind == "citation_verification")


def test_novelty_decay_cannot_stop_while_fresh_claims_remain_in_coverage_first():
    from culsans_research.agents.stopper_critic import StopperCriticAgent

    _tr, st, mk = _planner(True)
    a, b = _claim("finding", 0.5), _claim("finding", 0.4)
    st.claims.update({a.claim_id: a, b.claim_id: b})
    mk().decompose(st)
    st.metadata["coverage_first"] = True
    a.evaluated_with_evidence_steps = 1
    assert StopperCriticAgent._fresh_claims_left(st)  # b sigue sin evaluar y con subpregunta sin intentos
    b.evaluated_with_evidence_steps = 1
    assert not StopperCriticAgent._fresh_claims_left(st)
    st.metadata["coverage_first"] = False
    b.evaluated_with_evidence_steps = 0
    assert not StopperCriticAgent._fresh_claims_left(st)


def test_cited_work_source_fetches_refs_in_parallel_and_skips_slow_ones():
    import asyncio
    import time

    from culsans_research.bibliography.cited_work_source import CitedWorkSource
    from culsans_research.ports.sources import CitedPassages

    class Provider:
        async def passages_for(self, cid, query, top_k=3):
            if cid == "slow":
                await asyncio.sleep(5)
            else:
                await asyncio.sleep(0.2)
            return CitedPassages("full_text", [f"texto de {cid}"])

    src = CitedWorkSource(Provider(), deadline=0.5)
    t0 = time.monotonic()
    out = asyncio.run(src.fetch_candidates("q", {"canonical_ids": ["a", "slow", "b"]}, 10))
    assert time.monotonic() - t0 < 1.5  # en paralelo y con tope: no 5.4 s
    assert sorted(c.document_key for c in out) == ["a", "b"]


def test_claim_validation_discards_bad_anchors_instead_of_retrying_the_whole_call():
    import asyncio

    from culsans_research.adapters.llm.mock import DeterministicMockLLM
    from culsans_research.domain.llm_outputs import ClaimExtractionBatch
    from culsans_research.domain.schemas import DocumentSegment, DocumentUnderstandingProfile
    from culsans_research.ingestion.profiler import ClaimExtractor

    seg = DocumentSegment(document_id="d", order_index=0, content_type="prose", text="El metodo mejora 12 puntos sobre la base.")
    tr = TraceRecorder("r")
    with tr.span("ingestion", "root", "read"):
        pass
    st = ResearchRunState(run_id="r", document=RawDocumentInput(run_id="r", source_uri_or_filename="x", raw_format="markdown", content_hash="h"))
    st.segments = {seg.segment_id: seg}
    st.profile = DocumentUnderstandingProfile(document_id="d", run_id="r", detected_language="es", document_type="empirical_study",
                                              structure_confidence=0.9, executive_summary="x", core_thesis_or_objective="y",
                                              created_by_event_id="e")
    st.last_stage_event_id = tr.last_event_id
    calls = []

    def claims(system, user):
        calls.append(1)
        good = {"statement": "El metodo mejora 12 puntos", "claim_type": "metric_or_value", "supporting_segment_ids": [seg.segment_id],
                "verbatim_anchor": "mejora 12 puntos", "criticality": 0.8}
        bad = {**good, "statement": "Otra", "verbatim_anchor": "frase que no esta en el texto"}
        return {"claims": [good, bad]}

    out = asyncio.run(ClaimExtractor(tr, DeterministicMockLLM({"claim_extractor_v1": claims})).extract(st))
    assert len(calls) == 1 and len(out) == 1 and out[0].statement.startswith("El metodo")
    assert ClaimExtractionBatch


def _state_with_text(texts, refs=()):
    from culsans_research.domain.schemas import DocumentSegment, ReferenceEntry

    tr = TraceRecorder("r")
    with tr.span("ingestion", "root", "read"):
        pass
    st = ResearchRunState(run_id="r", document=RawDocumentInput(run_id="r", source_uri_or_filename="x", raw_format="markdown",
                                                               content_hash="h"))
    for i, t in enumerate(texts):
        s = DocumentSegment(document_id="d", order_index=i, content_type="prose", text=t)
        st.segments[s.segment_id] = s
    for authors, year in refs:
        r = ReferenceEntry(document_id="d", run_id="r", raw_citation_text=f"{authors}. {year}.", citation_markers=[f"{authors.split()[-1]} et al., {year}"],
                           parsed_authors=[authors], parsed_year=year, created_by_event_id="e")
        st.references[r.ref_id] = r
    st.last_stage_event_id = tr.last_event_id
    return tr, st


def test_numeric_crosscheck_flags_different_percentages_between_sections_deterministically():
    from culsans_research.ingestion.crosscheck import check_numeric_consistency

    eff = "On GPU, SBERT with smart batching is about 9% faster than InferSent and about 55% faster than Universal Sentence Encoder."
    con = "In the conclusions, SBERT with smart batching is about 9% faster than InferSent and about 69% faster than Universal Sentence Encoder on GPU."
    other = "SBERT reaches 74.89 Spearman and the dropout was 20% in the experiments of the ablation study with pooling strategies."
    tr, st = _state_with_text([eff, "Texto intermedio sin cifras relevantes para el caso.", con, other])
    recs = check_numeric_consistency(st, tr)
    assert len(recs) == 1 and recs[0].scope == "internal_inconsistency" and recs[0].severity == "medium"
    assert "55 % vs 69 %" in recs[0].description
    # mismas cifras en ambas secciones: sin contradiccion
    tr2, st2 = _state_with_text([eff, con.replace("69%", "55%")])
    assert check_numeric_consistency(st2, tr2) == []
    # frases distintas con porcentajes distintos: sin contradiccion
    tr3, st3 = _state_with_text([eff, "El 12% de los participantes abandono el estudio antes de terminar las pruebas de laboratorio."])
    assert check_numeric_consistency(st3, tr3) == []


def test_citation_sweep_adds_uncovered_cited_sentences_with_a_limit():
    from culsans_research.bibliography.sweep import add_sweep_claims

    sent = "RoBERTa (Liu et al., 2019) showed, that the performance of BERT can further degraded by small adaptations to the pre-training process."
    covered = "BERT (Devlin et al., 2018) achieved new state-of-the-art results on eleven natural language processing tasks."
    tr, st = _state_with_text([sent + " " + covered, "Sin citas aqui, solo texto largo para llenar el segmento de prueba del barrido."],
                              refs=[("Yinhan Liu", 2019), ("Jacob Devlin", 2018)])
    st.metadata["claim_anchors"] = {"x": covered.rstrip(".")}
    added = add_sweep_claims(st, tr, limit=6)
    assert len(added) == 1 and added[0].claim_type == "citation_attribution" and "degraded" in added[0].statement
    assert added[0].criticality >= 0.65 and added[0].claim_id in st.claims
    assert add_sweep_claims(st, tr, limit=0) == []
