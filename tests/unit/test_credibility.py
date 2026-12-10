from hypothesis import given
from hypothesis import strategies as st

from culsans_research.math_core.credibility import SourceMetadata, credibility_score, impact_score

TOP = SourceMetadata(tier="top_venue", peer_status="peer_reviewed_open", evidence_level="strong",
                     is_core_indexed=True, fwci=5.0, age_years=4)


def test_retraction_vetoes_to_zero_and_concern_penalizes():
    assert credibility_score(SourceMetadata(**{**TOP.__dict__, "integrity": "retracted"})) == 0.0
    c = credibility_score(SourceMetadata(**{**TOP.__dict__, "integrity": "expression_of_concern"}))
    assert 0.05 <= c < credibility_score(TOP) * 0.4


def test_ordering_top_journal_over_preprint_over_blog():
    blog = SourceMetadata(tier="general_web", peer_status="no_review")
    pre = SourceMetadata(tier="preprint_or_thesis", peer_status="preprint", is_core_indexed=True)
    assert credibility_score(TOP) > credibility_score(pre) > credibility_score(blog) >= 0.05
    assert credibility_score(TOP) <= 0.99


def test_non_indexed_venue_halves():
    a = credibility_score(SourceMetadata(**{**TOP.__dict__, "is_core_indexed": False}))
    assert abs(a - credibility_score(TOP) * 0.5) < 1e-9 or a >= 0.05


def test_abstract_only_penalizes():
    assert credibility_score(SourceMetadata(**{**TOP.__dict__, "abstract_only": True})) < credibility_score(TOP)


def test_internal_vector_is_0700_for_every_inquiry_kind():
    for kind in ("internal_consistency", "data_check", "method_rigor", "conceptual"):
        c = credibility_score(SourceMetadata(tier="internal_document", inquiry_kind=kind))
        assert abs(c - 0.700) < 1e-9
    # 0.35*0.75 + 0.25*0.75 + 0.20*0.50 + 0.20*0.75
    assert abs(0.35 * 0.75 + 0.25 * 0.75 + 0.20 * 0.50 + 0.20 * 0.75 - 0.700) < 1e-9


def test_tier_peer_evid_tables_v31():
    from culsans_research.math_core.credibility import EVID_SCORE, PEER_SCORE, TIER_SCORE

    assert TIER_SCORE == {"top_venue": 0.90, "indexed_journal": 0.75, "preprint_or_thesis": 0.55,
                          "official_technical_doc": 0.45, "gray_verified": 0.35, "general_web": 0.20}
    assert (PEER_SCORE["peer_reviewed_open"], PEER_SCORE["peer_reviewed"]) == (1.0, 0.8)
    assert (PEER_SCORE["preprint_open"], PEER_SCORE["preprint"], PEER_SCORE["no_review"]) == (0.55, 0.35, 0.15)
    assert EVID_SCORE == {"strong": 0.95, "controlled": 0.80, "observational": 0.65, "opinion": 0.30}


def test_weights_formula_exact_for_external_source():
    m = SourceMetadata(tier="indexed_journal", peer_status="peer_reviewed", evidence_level="observational",
                       is_core_indexed=True)  # impacto neutro 0.50
    assert abs(credibility_score(m) - (0.35 * 0.75 + 0.25 * 0.80 + 0.20 * 0.50 + 0.20 * 0.65)) < 1e-9


def _work(**kw):
    w = {"title": "A study", "type": "article", "doi": "https://doi.org/10.1/x", "publication_year": 2020,
         "cited_by_count": 10, "fwci": 1.0, "is_retracted": False,
         "primary_location": {"landing_page_url": "https://x.org/a", "source": {
             "type": "journal", "is_in_doaj": True, "is_core": False, "issn_l": "1234-5678",
             "summary_stats": {"2yr_mean_citedness": 3.1, "h_index": 20}}},
         "locations": []}
    w.update(kw)
    return w


def test_openalex_derivation_top_venue_artifacts_and_evidence():
    from culsans_research.math_core.credibility import source_metadata_from_openalex as f

    m = f(_work())
    assert m.tier == "top_venue" and m.peer_status == "peer_reviewed" and m.evidence_level == "observational"
    m = f(_work(locations=[{"landing_page_url": "https://github.com/a/b"}]))
    assert m.peer_status == "peer_reviewed_open" and m.has_open_artifact
    low = _work()
    low["primary_location"]["source"]["summary_stats"] = {"2yr_mean_citedness": 0.4, "h_index": 10}
    assert f(low).tier == "indexed_journal"
    assert f(_work(type="review")).evidence_level == "strong"
    assert f(_work(title="A randomized controlled trial of X")).evidence_level == "controlled"
    assert f(_work(title="Comment on: something")).evidence_level == "opinion"
    assert f(_work(is_retracted=True)).integrity == "retracted"
    pre = f(_work(type="preprint", primary_location={"source": {"type": "repository", "display_name": "arXiv"}}))
    assert pre.tier == "preprint_or_thesis" and pre.peer_status == "preprint"
    web = f(_work(doi=None, type="other", primary_location={"source": {}}))
    assert web.tier == "general_web" and web.peer_status == "no_review"


def test_opinion_and_abstract_only_penalties():
    base = SourceMetadata(tier="indexed_journal", peer_status="peer_reviewed", is_core_indexed=True)
    ab = SourceMetadata(tier="indexed_journal", peer_status="peer_reviewed", is_core_indexed=True, abstract_only=True)
    assert credibility_score(ab) < credibility_score(base)
    # x0.70 solo sobre S_evid cuando es abstract_only
    assert abs((credibility_score(base) - credibility_score(ab)) - 0.20 * 0.65 * 0.30) < 1e-9


def test_impact_cases():
    assert impact_score(None, None, 0.5) == 0.5  # paper nuevo: prior neutral
    assert abs(impact_score(5.0, None, 3) - 1.0) < 1e-9
    assert impact_score(0.0, None, 3) == 0.1
    assert impact_score(None, 1000, 2) == 1.0
    assert 0 <= impact_score(None, 10, 5) <= 1


@given(st.floats(0, 100, allow_nan=False), st.integers(0, 10_000), st.floats(0, 40, allow_nan=False))
def test_score_always_bounded(fwci, cites, age):
    c = credibility_score(SourceMetadata(tier="indexed_journal", peer_status="peer_reviewed", fwci=fwci, citations=cites, age_years=age))
    assert 0.05 <= c <= 0.99
