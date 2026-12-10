import numpy as np
import pytest

from culsans_research.adapters.llm.mock import DeterministicMockLLM, HashEmbedder
from culsans_research.adapters.vector.memory import InMemoryNumpyIndex
from culsans_research.agents.llm_utils import LLMValidationError, call_validated
from culsans_research.agents.planner_router import PlannerRouterAgent
from culsans_research.bibliography.extractor import CitationContextLinker, ReferenceExtractor, parse_reference
from culsans_research.bibliography.resolver import ReferenceResolver
from culsans_research.domain.llm_outputs import ClaimExtractionBatch
from culsans_research.domain.schemas import ExtractedClaim, RawDocumentInput
from culsans_research.domain.state import ResearchRunState
from culsans_research.ingestion.profiler import ClaimExtractor
from culsans_research.ingestion.segmenter import segment_text
from culsans_research.math_core.bandits import ThompsonBandit
from culsans_research.math_core.epistemics import Mass, status_from_mass
from culsans_research.prompts.loader import load_prompt
from culsans_research.tracing import TraceRecorder
from tests.integration.fakes import DOC, FakeLookup


def make_state():
    tr = TraceRecorder("r")
    with tr.span("ingestion", "root", "read"):
        pass
    st = ResearchRunState(run_id="r", document=RawDocumentInput(run_id="r", source_uri_or_filename="x", raw_format="markdown", content_hash="h"))
    st.segments = {s.segment_id: s for s in segment_text(st.document.document_id, DOC)}
    st.last_stage_event_id = tr.last_event_id
    return tr, st


def test_segmenter_handles_missing_headings_and_tables():
    segs = segment_text("d", "Solo texto sin encabezados.\n\n| a | b |\n| 1 | 2 |\n")
    assert [s.inferred_section for s in segs] == [None, None]
    assert [s.content_type for s in segs] == ["prose", "table"]
    refs = [s for s in segment_text("d", DOC) if s.content_type == "reference_entry"]
    assert len(refs) == 3


def test_prompts_are_versioned_and_hash_stable():
    p = load_prompt("scientific_verifier")
    assert p.version == "v1" and len(p.sha256) == 64 and p.sha256 == load_prompt("scientific_verifier").sha256
    assert "ALINEACIÓN DE ALCANCE" in p.system


async def test_inmemory_index_novelty_and_filters():
    idx = InMemoryNumpyIndex()
    v = np.eye(3)
    await idx.upsert(["a", "b", "c"], v, [{"run_id": "r1"}, {"run_id": "r1"}, {"run_id": "r2"}])
    assert (await idx.search(np.array([1.0, 0, 0]), 5, {"run_id": "r1"}))[0][0] == "a"
    assert abs(await idx.max_similarity(np.array([0, 0, 1.0]), {"run_id": "r1"})) < 1e-9
    assert await idx.max_similarity(np.array([1.0, 0, 0]), {"run_id": "nada"}) == 0.0


async def test_hash_embedder_is_deterministic_and_normalized():
    e = HashEmbedder()
    a, b = await e.embed(["p<0.05 efecto"]), await e.embed(["p<0.05 efecto"])
    assert np.allclose(a, b) and abs(np.linalg.norm(a[0]) - 1) < 1e-9


async def test_call_validated_feeds_back_errors_then_gives_up():
    good = {"claims": []}
    llm = DeterministicMockLLM({"t": [{"claims": [{"statement": "s", "claim_type": "finding", "supporting_segment_ids": ["zzz"],
                                                   "verbatim_anchor": "a", "criticality": 0.5}], }, good]})

    def validator(b: ClaimExtractionBatch):
        if any(i == "zzz" for c in b.claims for i in c.supporting_segment_ids):
            raise ValueError("segment_id inexistente: zzz")

    res = await call_validated(llm, task="t", system="s", user="u", response_model=ClaimExtractionBatch, validator=validator)
    assert res.attempts == 2 and "RECHAZADA" in llm.calls[1]["user"] and "zzz" in llm.calls[1]["user"]
    bad = DeterministicMockLLM({"t": lambda s, u: {"claims": "no es lista"}})
    with pytest.raises(LLMValidationError):
        await call_validated(bad, task="t", system="s", user="u", response_model=ClaimExtractionBatch)
    assert len(bad.calls) == 3  # 1 intento + 2 reintentos


async def test_claim_extractor_rejects_invented_anchor_and_segment():
    tr, st = make_state()
    from culsans_research.domain.schemas import DocumentUnderstandingProfile
    st.profile = DocumentUnderstandingProfile(document_id="d", run_id="r", detected_language="es", document_type="other",
                                              structure_confidence=0.9, executive_summary="x", core_thesis_or_objective="y",
                                              created_by_event_id=st.last_stage_event_id)
    real = next(s for s in st.segments.values() if "N=120" in s.text).segment_id
    mk = lambda seg, anchor: {"claims": [{"statement": "s", "claim_type": "finding", "supporting_segment_ids": [seg],
                                          "verbatim_anchor": anchor, "criticality": 0.5}]}
    llm = DeterministicMockLLM({"claim_extractor_v1": [mk("seg_inventado", "N=120"), mk(real, "texto que no existe"), mk(real, "N=120 pacientes")]})
    claims = await ClaimExtractor(tr, llm).extract(st)
    assert len(claims) == 1 and len(llm.calls) == 3


def test_reference_parsing_and_linking():
    p = parse_reference("[14] Smith, J., Lee, K. (2021). Latency reduction in X. Nature. doi:10.1038/abc.1")
    assert p["doi"] == "10.1038/abc.1" and p["year"] == 2021 and p["title"] == "Latency reduction in X"
    tr, st = make_state()
    refs = ReferenceExtractor(tr).extract(st)
    assert len(refs) == 3
    abstract = next(s for s in st.segments.values() if "N=120" in s.text)
    claim = ExtractedClaim(document_id="d", run_id="r", statement="Smith demostro", claim_type="citation_attribution",
                           supporting_segment_ids=[abstract.segment_id], criticality=0.8, created_by_event_id=st.last_stage_event_id)
    st.claims[claim.claim_id] = claim
    links = CitationContextLinker(tr).link(st)
    smith = next(r for r in st.references.values() if "Smith" in r.raw_citation_text)
    assert links[claim.claim_id] == [smith.ref_id]


async def test_resolver_classifies_exact_ghost_and_retracted():
    tr, st = make_state()
    ReferenceExtractor(tr).extract(st)
    recs = await ReferenceResolver(tr, FakeLookup()).audit(st)
    by_status = {r.resolution_status for r in recs}
    assert by_status == {"resolved_exact", "unresolved_ghost"} or "resolved_fuzzy" in by_status
    assert sum(r.resolution_status == "unresolved_ghost" for r in recs) == 1
    assert sum(r.integrity_status == "retracted" for r in recs) == 1
    ghost_ctr = [c for c in st.contradictions.values() if c.severity == "critical"]
    assert len(ghost_ctr) == 1 and ghost_ctr[0].side_b_ref in st.references


def test_planner_decomposes_by_claim_type_and_routes():
    tr, st = make_state()
    seg = next(iter(st.segments))
    ev = st.last_stage_event_id
    for t, c in [("finding", 0.9), ("citation_attribution", 0.8), ("citation_attribution", 0.4), ("implication", 0.5)]:
        cl = ExtractedClaim(document_id="d", run_id="r", statement=f"{t}", claim_type=t, supporting_segment_ids=[seg],
                            criticality=c, created_by_event_id=ev)
        st.claims[cl.claim_id] = cl
    sources = ["document_segments", "academic_corpus", "cited_work_fulltext"]
    pl = PlannerRouterAgent(tr, ThompsonBandit(np.random.default_rng(0)), sources)
    qs = pl.decompose(st)
    kinds = sorted(q.inquiry_kind for q in qs)
    assert kinds.count("citation_verification") == 2  # toda citation_attribution genera 1 (v3.1)
    assert len(qs) == 5  # critica(finding)=2, critica(cita)=1, no critica(cita)=1, no critica(implication)=1
    assert kinds.count("literature_validation") == 1 and kinds.count("method_rigor") == 1
    q, dec = pl.select(st)
    assert q.attempts == 1 and q.status == "in_progress" and dec.selected_source_id in sources
    assert dec.question_id == q.question_id and set(dec.sampled_scores) <= set(sources)
    # sin cited_work_fulltext no se crean subpreguntas de verificacion de cita
    st2 = st.model_copy(deep=True); st2.subquestions = {}
    qs2 = PlannerRouterAgent(tr, ThompsonBandit(np.random.default_rng(0)), ["document_segments"]).decompose(st2)
    assert "citation_verification" not in {q.inquiry_kind for q in qs2}


def test_planner_exhausts_questions_and_returns_none():
    tr, st = make_state()
    cl = ExtractedClaim(document_id="d", run_id="r", statement="x", claim_type="hypothesis",
                        supporting_segment_ids=[next(iter(st.segments))], criticality=0.9, created_by_event_id=st.last_stage_event_id)
    st.claims[cl.claim_id] = cl
    pl = PlannerRouterAgent(tr, ThompsonBandit(np.random.default_rng(0)), ["academic_corpus"])
    pl.decompose(st)
    for _ in range(3):
        assert pl.select(st) is not None
    assert pl.select(st) is None  # max_attempts agotado -> exhausted


def test_status_from_mass_thresholds():
    assert status_from_mass(Mass(0.7, 0.05, 0.25)) == "supported"
    assert status_from_mass(Mass(0.05, 0.6, 0.35)) == "contradicted"
    assert status_from_mass(Mass(0.1, 0.1, 0.8)) == "insufficient_evidence"
    assert status_from_mass(Mass(0.4, 0.3, 0.3)) == "partially_supported"
