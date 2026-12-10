"""v3.1 §11.5 / A5: literatura gris, titulo truncado (Chard), retractaciones y enlace cita-afirmacion."""

import httpx
import pytest

from culsans_research.adapters.http import CachedHttp
from culsans_research.adapters.sources.crossref_openalex import CrossrefOpenAlexLookup
from culsans_research.bibliography.extractor import (
    CitationContextLinker,
    ReferenceExtractor,
    anchor_window,
    expand_numeric_citation,
)
from culsans_research.bibliography.gray import HttpUrlChecker, extract_url
from culsans_research.bibliography.resolver import ReferenceResolver
from culsans_research.domain.schemas import (
    CitationAuditRecord,
    ExtractedClaim,
    RawDocumentInput,
    ReferenceEntry,
)
from culsans_research.domain.state import ResearchRunState
from culsans_research.ingestion.segmenter import segment_text
from culsans_research.ports.sources import WorkMetadata
from culsans_research.tracing import TraceRecorder


class NoneLookup:
    async def by_identifier(self, x):
        return None

    async def search(self, title, first_author, year):
        return []


class WorkLookup(NoneLookup):
    def __init__(self, works):
        self.works = works
        self.queries = []

    async def search(self, title, first_author, year):
        self.queries.append(title)
        return self.works


def state_with(refs: list[str]):
    tr = TraceRecorder("r")
    with tr.span("ingestion", "root", "read"):
        pass
    st = ResearchRunState(run_id="r", document=RawDocumentInput(run_id="r", source_uri_or_filename="x", raw_format="markdown", content_hash="h"))
    body = "# Paper\n\nTexto.\n\n## Referencias\n\n" + "\n".join(refs) + "\n"
    st.segments = {s.segment_id: s for s in segment_text(st.document.document_id, body)}
    st.last_stage_event_id = tr.last_event_id
    ReferenceExtractor(tr).extract(st)
    return tr, st


def http_for(table):
    def h(req: httpx.Request):
        for key, resp in table.items():
            if key in str(req.url):
                return resp(req) if callable(resp) else resp
        return httpx.Response(404)

    return CachedHttp(httpx.AsyncClient(transport=httpx.MockTransport(h)), None, retries=0, wait_base=0)


async def test_gray_literature_is_not_a_ghost_when_url_alive_or_archived():
    refs = [
        "[1] Wolf, M. (2020). Badging standard for open research artifacts. Technical report. https://example.org/badging",
        "[2] Doe, J. (2019). Workshop bulletin on provenance. https://dead.example.org/x",
        "[3] Ghost, A. (2018). Quantum banana gradients. Journal of Nowhere, vol. 4, pp. 1-9.",
        "[4] Arch, B. (2017). Old software manual. https://old.example.org/m",
    ]
    tr, st = state_with(refs)
    checker = HttpUrlChecker(http_for({
        "archive.org/wayback/available": lambda r: httpx.Response(200, json={"archived_snapshots": (
            {"closest": {"available": True, "url": "https://web.archive.org/x"}} if "old.example" in str(r.url) else {})}),
        "example.org/badging": httpx.Response(200),
        "dead.example.org": httpx.Response(500),
        "old.example.org": httpx.Response(404),
    }))
    recs = await ReferenceResolver(tr, NoneLookup(), url_checker=checker).audit(st)
    by = {r.ref_id: r for r in recs}
    s = {st.references[i].raw_citation_text[:3]: by[i] for i in by}
    assert s["[1]"].resolution_status == "unindexed_gray_literature" and s["[1]"].severity == "low"
    assert s["[4]"].resolution_status == "unindexed_gray_literature"  # captura en Wayback
    assert s["[2]"].resolution_status == "unverified_gray_source" and s["[2]"].severity == "medium"
    assert s["[3]"].resolution_status == "unresolved_ghost" and s["[3]"].severity == "critical"
    # solo la fantasma genera ContradictionRecord critico
    crit = [c for c in st.contradictions.values()]
    assert len(crit) == 1 and crit[0].severity == "critical"


async def test_gray_without_checker_is_unverified_not_ghost_and_ambiguous_without_markers():
    tr, st = state_with(["[1] Doe, J. (2019). Some internal report. https://x.org/r", "[2] Plain, P. (2015). A title only."])
    recs = await ReferenceResolver(tr, NoneLookup()).audit(st)
    assert [r.resolution_status for r in recs] == ["unverified_gray_source", "ambiguous"]
    assert not st.contradictions


async def test_declared_invalid_doi_is_ghost_even_with_url():
    tr, st = state_with(["[1] Lee, K. (2020). Title here. doi:10.9999/does.not.exist https://x.org/p"])
    recs = await ReferenceResolver(tr, NoneLookup()).audit(st)
    assert recs[0].resolution_status == "unresolved_ghost"


async def test_truncated_title_is_rescued_with_full_raw_text_query():
    raw = ("[1] Chard, K., Tuecke, S., Foster, I. (2016). Globus Auth: A research identity and access management "
           "platform. IEEE International Conference on e-Science.")
    tr, st = state_with([raw])
    ref = next(iter(st.references.values()))
    st.references[ref.ref_id] = ref.model_copy(update={"parsed_title": None})  # el parser fallo (o vino truncado)
    work = WorkMetadata("10.1109/escience.2016.7", "Globus Auth: A research identity and access management platform",
                        ["Chard, K.", "Tuecke, S.", "Foster, I."], 2016)
    lk = WorkLookup([work])
    recs = await ReferenceResolver(tr, lk).audit(st)
    assert recs[0].resolution_status == "resolved_fuzzy" and recs[0].canonical_doi_or_id == work.canonical_id
    assert any("Globus Auth: A research" in q for q in lk.queries)  # consulta con el texto completo


async def test_pubmed_esummary_marks_retraction():
    def h(req: httpx.Request):
        u = str(req.url)
        if "crossref.org/works/10.1/x" in u:
            return httpx.Response(200, json={"message": {"DOI": "10.1/x", "title": ["T"], "author": [{"family": "A", "given": "B"}],
                                                          "issued": {"date-parts": [[2015]]}}})
        if "openalex.org" in u:
            return httpx.Response(404)
        if "esummary" in u:
            return httpx.Response(200, json={"result": {"123456": {"pubtype": ["Journal Article", "Retracted Publication"]}}})
        return httpx.Response(404)

    lookup = CrossrefOpenAlexLookup(httpx.AsyncClient(transport=httpx.MockTransport(h)), backoff=0)
    tr, st = state_with(["[1] A, B. (2015). T. Some Journal. doi:10.1/x PMID: 123456"])
    recs = await ReferenceResolver(tr, lookup).audit(st)
    assert recs[0].integrity_status == "retracted"


def test_numeric_ranges_and_windows():
    assert expand_numeric_citation("1,3-5") == [1, 3, 4, 5] and expand_numeric_citation("2–4") == [2, 3, 4]
    text = "Primera frase. Un metodo previo [2] funciona. Otra frase sin cita. Cuarta frase [9]."
    w = anchor_window(text, "un metodo previo [2] funciona")
    assert "[2]" in w and "[9]" not in w


def test_link_phase1_regex_numeric_and_author_year_with_marker_backup():
    refs = ["[1] Smith, J., Lee, K. (2021). Latency in X. Nature.", "[2] Brown, T. (2019). Other work. Science.",
            "[3] Gray, A. (2018). Third work. Cell."]
    tr, st = state_with(refs)
    seg = next(iter(s for s in st.segments.values() if s.content_type != "reference_entry"))
    st.segments[seg.segment_id] = seg.model_copy(update={
        "text": "Intro neutra. Otra neutra. Cierre neutro. La latencia cae (Brown, 2019) segun el metodo. Relleno uno. Relleno dos. Resultado previo [1,3]. Cierre."})
    st.last_stage_event_id = tr.last_event_id

    def claim(stmt, anchor):
        c = ExtractedClaim(document_id="d", run_id="r", statement=stmt, claim_type="finding",
                           supporting_segment_ids=[seg.segment_id], criticality=0.8, created_by_event_id="e")
        st.claims[c.claim_id] = c
        st.metadata.setdefault("claim_anchors", {})[c.claim_id] = anchor
        return c

    c_num = claim("resultado previo", "Resultado previo [1,3]")
    c_ay = claim("la latencia cae", "La latencia cae (Brown, 2019) segun el metodo")
    c_back = claim("frase neutra", "Intro neutra")
    st.metadata["claim_markers"] = {c_back.claim_id: ["[2]"]}
    CitationContextLinker(tr).link(st)
    by_n = {r.raw_citation_text[:3]: r.ref_id for r in st.references.values()}
    links = st.metadata["claim_refs"]
    assert set(links[c_num.claim_id]) == {by_n["[1]"], by_n["[3]"]}
    assert links[c_ay.claim_id] == [by_n["[2]"]]
    assert links[c_back.claim_id] == [by_n["[2]"]]  # fase 2: cited_ref_markers del prompt


def test_extract_url_strips_punctuation():
    assert extract_url("see https://a.org/x). more") == "https://a.org/x"


def test_abstract_only_validator_blocks_misrepresentation():
    kw = dict(run_id="r", ref_id="ref_1", resolution_status="resolved_exact", matched_metadata_similarity=1.0,
              integrity_status="clean", attribution_fidelity="misrepresented_contradicts", created_by_event_id="e")
    for level in ("abstract_only", "metadata_only", "unavailable"):
        rec = CitationAuditRecord(content_access_level=level, **kw)
        assert rec.attribution_fidelity == "unverifiable_paywall"
    ok = CitationAuditRecord(content_access_level="full_text", **kw)
    assert ok.attribution_fidelity == "misrepresented_contradicts"
    exc = CitationAuditRecord(content_access_level="abstract_only", abstract_explicit_contradiction=True, **kw)
    assert exc.attribution_fidelity == "misrepresented_contradicts"
    ok.content_access_level = "abstract_only"  # tambien al reasignar
    assert ok.attribution_fidelity == "unverifiable_paywall"


def test_reference_entry_model_roundtrip():
    r = ReferenceEntry(document_id="d", run_id="r", raw_citation_text="x", created_by_event_id="e")
    assert r.parsed_doi_or_arxiv is None


@pytest.mark.parametrize("raw,expect", [("[1] A. (2020). T. Journal of X, vol. 3.", True), ("[1] A. (2020). Blog post.", False)])
def test_formal_metadata_detection(raw, expect):
    from culsans_research.bibliography.gray import has_formal_metadata

    assert has_formal_metadata(raw, False) is expect


# ---------------------------------------------------------------- v3.1.2: fallo de red != fantasma
def _lookup(handler, retries=3):
    return CrossrefOpenAlexLookup(httpx.AsyncClient(transport=httpx.MockTransport(handler)), backoff=0, retries=retries)


GOOD = {"message": {"DOI": "10.1234/xyz", "title": ["Latency in X"], "author": [{"family": "Smith", "given": "J"}],
                    "issued": {"date-parts": [[2021]]}}}
RAW = "[1] Smith, J. (2021). Latency in X. Nature. doi:10.1234/xyz"


async def test_transient_errors_raise_lookup_unavailable_not_none():
    from culsans_research.adapters.sources.crossref_openalex import LookupUnavailable

    for status in (503, 429, 500):
        lk = _lookup(lambda r, s=status: httpx.Response(s))
        with pytest.raises(LookupUnavailable):
            await lk.by_identifier("10.1234/xyz")
        with pytest.raises(LookupUnavailable):
            await lk.search("A title", "Smith", 2021)

    def timeout(req):
        raise httpx.ReadTimeout("t")

    with pytest.raises(LookupUnavailable):
        await _lookup(timeout).by_identifier("10.1234/xyz")
    # 404 en ambos = no existe de verdad (None), no es un error
    assert await _lookup(lambda r: httpx.Response(404)).by_identifier("10.1234/xyz") is None


async def test_retry_with_backoff_then_success_after_transient_failures():
    n = {"c": 0}

    def h(req):
        if "crossref.org/works/10.1234/xyz" in str(req.url):
            n["c"] += 1
            return httpx.Response(503) if n["c"] < 3 else httpx.Response(200, json=GOOD)
        return httpx.Response(404)

    w = await _lookup(h).by_identifier("10.1234/xyz")
    assert w is not None and w.canonical_id == "10.1234/xyz" and n["c"] == 3  # exito al 3.er intento


async def test_resolver_marks_lookup_failed_without_ghost_or_critical_contradiction():
    tr, st = state_with([RAW, "[2] Doe, J. (2019). Other work. Science. doi:10.2345/yzw"])
    recs = await ReferenceResolver(tr, _lookup(lambda r: httpx.Response(503, text="x"), retries=2)).audit(st)
    assert [r.resolution_status for r in recs] == ["lookup_failed", "lookup_failed"]
    assert all(r.severity == "low" and "fallo de red" in (r.rationale or "") for r in recs)
    assert not st.contradictions  # ni ContradictionRecord critico ni fantasma


async def test_existing_doi_with_title_mismatch_is_ambiguous_not_ghost():
    def h(req):
        if "crossref.org/works/10.1234/xyz" in str(req.url):
            return httpx.Response(200, json={"message": {"DOI": "10.1234/xyz", "title": ["Completely different title"],
                                                         "author": [{"family": "Nobody", "given": "N"}],
                                                         "issued": {"date-parts": [[1999]]}}})
        return httpx.Response(404)

    tr, st = state_with([RAW])
    recs = await ReferenceResolver(tr, _lookup(h)).audit(st)
    assert recs[0].resolution_status == "ambiguous" and recs[0].canonical_doi_or_id == "10.1234/xyz"
    assert not st.contradictions


async def test_genuine_404_with_formal_metadata_is_still_a_ghost():
    tr, st = state_with(["[1] Ghost, A. (2018). Quantum banana gradients. Journal of Nowhere, vol. 4, pp. 1-9."])
    recs = await ReferenceResolver(tr, _lookup(lambda r: httpx.Response(404))).audit(st)
    assert recs[0].resolution_status == "unresolved_ghost"


async def test_retraction_check_failure_is_unknown_not_clean(monkeypatch):
    monkeypatch.delenv("OPENALEX_API_KEY", raising=False)

    def h(req):
        if "crossref.org/works/10.1234/xyz" in str(req.url):
            return httpx.Response(200, json=GOOD)
        return httpx.Response(429, text="Insufficient budget")  # OpenAlex agotado

    w = await _lookup(h, retries=2).by_identifier("10.1234/xyz")
    assert w is not None and w.integrity == "unknown" and "no comprobada" in (w.retraction_details or "")


async def test_openalex_api_key_and_retry_after_are_used(monkeypatch):
    monkeypatch.setenv("OPENALEX_API_KEY", "k-test")
    seen = {"n": 0, "params": {}}

    def h(req):
        if "openalex.org" in str(req.url):
            seen["params"] = dict(req.url.params)
            seen["n"] += 1
            if seen["n"] == 1:
                return httpx.Response(429, headers={"retry-after": "0"})
            return httpx.Response(200, json={"is_retracted": True})
        return httpx.Response(200, json=GOOD)

    w = await _lookup(h, retries=3).by_identifier("10.1234/xyz")
    assert seen["params"].get("api_key") == "k-test" and seen["n"] == 2
    assert w.integrity == "retracted"


# ---------------------------------------------------------------- v3.1.3: Semantic Scholar como 3.a fuente
def _s2(handler, key=None):
    from culsans_research.adapters.sources.semantic_scholar import SemanticScholarLookup

    return SemanticScholarLookup(CachedHttp(httpx.AsyncClient(transport=httpx.MockTransport(handler)), None, retries=1, wait_base=0), api_key=key)


S2_PAPER = {"paperId": "p1", "title": "SemEval-2012 Task 6: A Pilot on Semantic Textual Similarity",
            "authors": [{"name": "Eneko Agirre"}, {"name": "Mona Diab"}], "year": 2012, "externalIds": {"DOI": "10.1234/SemEval.2012"}}
ACL_RAW = ("[1] Eneko Agirre, Mona Diab, Daniel Cer, and Aitor Gonzalez-Agirre. 2012. SemEval-2012 Task 6: A Pilot on Semantic "
           "Textual Similarity. In Proceedings of the First Joint Conference on Lexical and Computational Semantics.")


async def test_semantic_scholar_by_doi_title_and_api_key_header():
    seen = {}

    def h(req):
        seen["key"] = req.headers.get("x-api-key")
        if "/paper/DOI:" in str(req.url):
            return httpx.Response(200, json=S2_PAPER)
        return httpx.Response(200, json={"data": [S2_PAPER]})

    lk = _s2(h, key="s2-test")
    w = await lk.by_identifier("10.1234/semeval.2012")
    assert w.canonical_id == "10.1234/semeval.2012" and w.year == 2012 and seen["key"] == "s2-test"
    assert (await lk.search("SemEval-2012 Task 6", "Agirre", 2012))[0].title.startswith("SemEval-2012")
    assert await _s2(lambda r: httpx.Response(404)).by_identifier("10.1234/zzz") is None


async def test_resolver_uses_semantic_scholar_before_declaring_ghost():
    tr, st = state_with([ACL_RAW])
    # Crossref/OpenAlex no lo conocen (404 / vacio) -> sin 3.a fuente seria fantasma (tiene 'In Proceedings')
    res = ReferenceResolver(tr, _lookup(lambda r: httpx.Response(404)))
    assert (await res.audit(st))[0].resolution_status == "unresolved_ghost"
    tr2, st2 = state_with([ACL_RAW])
    recs = await ReferenceResolver(tr2, _lookup(lambda r: httpx.Response(404)),
                                   secondary=_s2(lambda r: httpx.Response(200, json={"data": [S2_PAPER]}))).audit(st2)
    assert recs[0].resolution_status in ("resolved_fuzzy", "resolved_exact") and recs[0].canonical_doi_or_id == "10.1234/semeval.2012"
    assert not st2.contradictions


async def test_semantic_scholar_network_failure_is_lookup_failed_not_ghost_and_retry_after_is_respected():
    tr, st = state_with([ACL_RAW])
    calls = {"n": 0}

    def h(req):
        calls["n"] += 1
        return httpx.Response(429, headers={"retry-after": "0"})

    recs = await ReferenceResolver(tr, _lookup(lambda r: httpx.Response(404)), secondary=_s2(h)).audit(st)
    assert recs[0].resolution_status == "lookup_failed" and calls["n"] >= 2  # reintento tras 429; NO fantasma
    assert not st.contradictions


# ---------------------------------------------------------------- v3.1.3: retractadas
WAKE_RAW = ("[1] Wakefield, A. J., Murch, S. H., Anthony, A. (1998). Ileal-lymphoid-nodular hyperplasia, non-specific colitis, and "
            "pervasive developmental disorder in children. The Lancet. doi:10.1016/S0140-6736(97)11096-0")


def _wake_handler(req):
    u = str(req.url)
    if "crossref.org/works/10.1016/s0140-6736(97)11096-0" in u.lower():
        return httpx.Response(200, json={"message": {
            "DOI": "10.1016/s0140-6736(97)11096-0", "title": ["RETRACTED: Ileal-lymphoid-nodular hyperplasia in children"],
            "author": [{"family": "Wakefield", "given": "AJ"}], "issued": {"date-parts": [[1998]]},
            "updated-by": [{"type": "correction", "source": "retraction-watch"},
                           {"type": "retraction", "source": "retraction-watch", "DOI": "10.1016/s0140-6736(10)60175-4"}]}})
    return httpx.Response(404)


async def test_crossref_updated_by_retraction_and_existing_doi_keeps_that_work():
    tr, st = state_with([WAKE_RAW])
    recs = await ReferenceResolver(tr, _lookup(_wake_handler)).audit(st)
    r = recs[0]
    # el DOI existe y el titulo coincide razonablemente: se conserva ESA obra (con su retractacion), no un resultado de busqueda
    assert r.resolution_status in ("resolved_exact", "resolved_fuzzy") and r.canonical_doi_or_id == "10.1016/s0140-6736(97)11096-0"
    assert r.integrity_status == "retracted" and "retraction-watch" in (r.retraction_details or "")


async def test_retracted_ref_cited_in_text_without_claim_still_produces_record_and_rule2():
    from culsans_research.agents.critic_rules import apply_critic_rules, compute_metrics, rule_inputs

    tr, st = state_with([WAKE_RAW])
    ref = next(iter(st.references.values()))
    st.references[ref.ref_id] = ref.model_copy(update={"in_text_mention_segment_ids": ["seg_x"]})  # citada en el texto, sin claim
    await ReferenceResolver(tr, _lookup(_wake_handler)).audit(st)
    ctr = [c for c in st.contradictions.values()]
    assert len(ctr) == 1 and ctr[0].severity == "high" and "RETRACTADA usada en el texto" in ctr[0].description
    ri = rule_inputs(st, compute_metrics(st))
    assert ri.retracted_as_support  # regla 2: defecto critico aunque ninguna afirmacion nuclear la cite
    assert apply_critic_rules("solid_and_consistent", 0.9, ri).label == "major_contradictions_or_gaps"
    # sin mencion ni claim: se informa (medium) pero no dispara la regla 2
    tr2, st2 = state_with([WAKE_RAW])
    await ReferenceResolver(tr2, _lookup(_wake_handler)).audit(st2)
    assert [c.severity for c in st2.contradictions.values()] == ["medium"]
    assert not rule_inputs(st2, compute_metrics(st2)).retracted_as_support
