"""v3.1.3: parseo robusto de referencias (ACL/APA/IEEE/Vancouver), des-guionado y enlace autor-anio.

Fragmentos reales del texto extraido de D19-1410 (Sentence-BERT) y de 2012.13427."""

import pytest

from culsans_research.bibliography.extractor import CitationContextLinker, ReferenceExtractor
from culsans_research.bibliography.refparse import (
    dehyphenate,
    hyphen_vocabulary,
    parse_reference,
    split_authors,
    surname_of,
)
from culsans_research.domain.schemas import ExtractedClaim, RawDocumentInput
from culsans_research.domain.state import ResearchRunState
from culsans_research.ingestion.segmenter import segment_text
from culsans_research.tracing import TraceRecorder

VOCAB = hyphen_vocabulary(["unsupervised corpora arguments proceedings textual monolingual crosslingual understanding pretraining"])

ACL = [
    ("Eneko Agirre, Mona Diab, Daniel Cer, and Aitor Gonzalez-Agirre. 2012. SemEval-2012 Task 6: A Pilot on Semantic Textual "
     "Similarity. In Proceed-ings of the First Joint Conference on Lexical and Computational Semantics.",
     ["Eneko Agirre", "Mona Diab", "Daniel Cer", "Aitor Gonzalez-Agirre"], 2012, "SemEval-2012 Task 6: A Pilot on Semantic Textual Similarity"),
    ("Bill Dolan, Chris Quirk, and Chris Brockett. 2004. Un-supervised Construction of Large Paraphrase Cor-pora: Exploiting "
     "Massively Parallel News Sources. In Proceedings of COLING 2004.",
     ["Bill Dolan", "Chris Quirk", "Chris Brockett"], 2004, "Unsupervised Construction of Large Paraphrase Corpora: Exploiting Massively Parallel News Sources"),
    ("Amita Misra, Brian Ecker, and Marilyn A. Walker. 2016. Measuring the Similarity of Sentential Ar-guments in Dialogue. "
     "In Proceedings of the SIGDIAL 2016 Conference.",
     ["Amita Misra", "Brian Ecker", "Marilyn A. Walker"], 2016, "Measuring the Similarity of Sentential Arguments in Dialogue"),
    ("Eneko Agirre, Daniel Cer, Mona Diab, Aitor Gonzalez- Agirre, and Weiwei Guo. 2013. *SEM 2013 shared task: Semantic "
     "Textual Similarity. In Second Joint Conference on Lexical and Computational Semantics.",
     ["Eneko Agirre", "Daniel Cer", "Mona Diab", "Aitor Gonzalez-Agirre", "Weiwei Guo"], 2013, "*SEM 2013 shared task: Semantic Textual Similarity"),
]


@pytest.mark.parametrize("raw,authors,year,title", ACL)
def test_acl_style_splits_authors_year_title_and_dehyphenates(raw, authors, year, title):
    p = parse_reference(raw, VOCAB)
    assert p["authors"] == authors  # separados: nunca toda la lista en un solo elemento
    assert p["year"] == year and p["title"] == title


def test_apa_ieee_vancouver_and_fullname_apa():
    p = parse_reference("[14] Smith, J., Lee, K. (2021). Latency reduction in X. Nature. doi:10.1038/abc.1")
    assert p["authors"] == ["Smith, J.", "Lee, K."] and p["title"] == "Latency reduction in X" and p["doi"] == "10.1038/abc.1"
    p = parse_reference("[1] J. Smith and K. Lee, \"Latency reduction in X,\" in Proc. ICML, 2021.")
    assert p["authors"] == ["J. Smith", "K. Lee"] and p["title"] == "Latency reduction in X" and p["year"] == 2021
    p = parse_reference("Jasny BR, Chin G, Chong L, Vignieri S. Data replication & reproducibility. Science. 2011;334:1225.")
    assert p["authors"] == ["Jasny BR", "Chin G", "Chong L", "Vignieri S"] and p["title"] == "Data replication & reproducibility"
    assert p["year"] == 2011
    p = parse_reference("Chard Kyle, Gaffney Niall, & Willis Craig. (2020). Toward Enabling Reproducibility. Advances in Parallel Computing, 36.")
    assert len(p["authors"]) == 3 and p["year"] == 2020 and p["title"] == "Toward Enabling Reproducibility"
    p = parse_reference("Ghostwriter, A. (2020). Quantum banana gradients. Journal of Nowhere.")
    assert p["authors"] == ["Ghostwriter, A."]  # un autor con inicial no se parte


def test_dehyphenation_keeps_legitimate_compounds():
    v = hyphen_vocabulary(["unsupervised arguments sentence encoder"])
    assert dehyphenate("Un-supervised learning", v) == "Unsupervised learning"
    assert dehyphenate("Sentential Ar-guments", v) == "Sentential Arguments"
    assert dehyphenate("Self-Consistency and Multi-Genre NLI", v) == "Self-Consistency and Multi-Genre NLI"  # 2.a parte en mayuscula
    assert dehyphenate("state-of-the-art and fine-tuning", v) == "state-of-the-art and fine-tuning"  # la union no esta en el documento
    assert dehyphenate("Gonzalez- Agirre", v) == "Gonzalez-Agirre"


def test_split_authors_and_surname_across_styles():
    assert split_authors("Smith, J., Lee, K. and Doe, A.") == ["Smith, J.", "Lee, K.", "Doe, A."]
    assert split_authors("A. B. Smith, C. Lee, and D. Doe") == ["A. B. Smith", "C. Lee", "D. Doe"]
    assert [surname_of(a) for a in ("Smith, J.", "Eneko Agirre", "J. Smith", "Jasny BR", "Gonzalez-Agirre")] == [
        "Smith", "Agirre", "Smith", "Jasny", "Gonzalez-Agirre"]


DOC = """# Paper

## Related Work

RoBERTa (Liu et al., 2019) showed that BERT can be improved with small changes to pre-training. Sentence-BERT builds on
SNLI (Bowman et al., 2015; Williams et al., 2018) and on STS (Cer et al., 2017).

## References

Yinhan Liu, Myle Ott, Naman Goyal, and Veselin Stoyanov. 2019. RoBERTa: A Robustly Optimized BERT Pre-training Approach. arXiv.
Samuel Bowman, Gabor Angeli, and Christopher Manning. 2015. A large annotated corpus for learning natural language inference. In Proceedings of EMNLP.
Adina Williams, Nikita Nangia, and Samuel Bowman. 2018. A broad-coverage challenge corpus for sentence understanding. In Proceedings of NAACL.
Daniel Cer, Mona Diab, Eneko Agirre, and Lucia Specia. 2017. SemEval-2017 Task 1: Semantic Textual Similarity. In Proceedings of SemEval.
"""


def _state():
    tr = TraceRecorder("r")
    with tr.span("ingestion", "root", "read"):
        pass
    st = ResearchRunState(run_id="r", document=RawDocumentInput(run_id="r", source_uri_or_filename="x", raw_format="markdown", content_hash="h"))
    st.segments = {s.segment_id: s for s in segment_text(st.document.document_id, DOC)}
    st.last_stage_event_id = tr.last_event_id
    ReferenceExtractor(tr).extract(st)
    return tr, st


def test_author_year_claims_link_to_their_reference_including_multi_citation_parentheses():
    tr, st = _state()
    refs = {r.parsed_authors[0].split()[-1]: r for r in st.references.values()}
    assert set(refs) == {"Liu", "Bowman", "Williams", "Cer"}  # autores separados -> apellido correcto
    seg = next(s for s in st.segments.values() if s.content_type == "prose" and "RoBERTa (Liu" in s.text)

    def claim(stmt, anchor):
        c = ExtractedClaim(document_id="d", run_id="r", statement=stmt, claim_type="citation_attribution",
                           supporting_segment_ids=[seg.segment_id], criticality=0.8, created_by_event_id="e")
        st.claims[c.claim_id] = c
        st.metadata.setdefault("claim_anchors", {})[c.claim_id] = anchor
        return c

    c1 = claim("RoBERTa mejora BERT", "RoBERTa (Liu et al., 2019) showed that BERT can be improved")
    c2 = claim("SBERT usa SNLI y MNLI", "SNLI (Bowman et al., 2015; Williams et al., 2018)")
    CitationContextLinker(tr).link(st)
    links = st.metadata["claim_refs"]
    assert refs["Liu"].ref_id in links[c1.claim_id]  # la ventana es +-1 oracion del ancla (spec)
    assert {refs["Bowman"].ref_id, refs["Williams"].ref_id} <= set(links[c2.claim_id])  # '(A, 2015; B, 2018)'
