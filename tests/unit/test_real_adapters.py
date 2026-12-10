import httpx
import pytest

from culsans_research.adapters.parsers.pdf import PdfParser, pdf_text_to_markdown
from culsans_research.adapters.sources.crossref_openalex import (
    CrossrefOpenAlexLookup,
    OpenAlexAbstractProvider,
)
from culsans_research.ingestion.registry import FormatRegistry


def make_pdf(lines: list[str]) -> bytes:
    """PDF minimo de una pagina con una linea de texto por elemento (Helvetica)."""
    def esc(s): return s.replace(chr(92), chr(92) * 2).replace("(", chr(92) + "(").replace(")", chr(92) + ")")
    content = "BT /F1 11 Tf 14 TL 50 750 Td " + " ".join(f"({esc(l)}) Tj T*" for l in lines) + " ET"
    objs = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(content)} >>\nstream\n{content}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offs = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{i} 0 obj\n{o}\nendobj\n".encode("latin-1")
    xref = len(out)
    out += f"xref\n0 {len(objs)+1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offs)
    out += f"trailer\n<< /Size {len(objs)+1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    return out


LINES = ["Abstract", "We study X with N=120 patients.", "1 Introduction", "Prior work suggests an effect [1].",
         "2 Methods", "A correlational design.", "References",
         "[1] Smith, J. (2021). A study of latency.", "Journal of Tests, 12.", "[2] Doe, A. (2020). Another work."]


async def test_pdf_parser_sections_and_references():
    raw = FormatRegistry.build_input("r1", "t.pdf", "pdf", make_pdf(LINES))
    segs = await FormatRegistry([PdfParser(min_words_per_page=0)]).parse(raw, make_pdf(LINES))
    sections = {s.inferred_section for s in segs}
    assert {"abstract", "introduction", "methods", "references"} <= sections
    refs = [s.text for s in segs if s.content_type == "reference_entry"]
    assert len(refs) == 2 and "Journal of Tests" in refs[0]


async def test_scanned_pdf_is_rejected_before_spending_tokens():

    from culsans_research.adapters.parsers.pdf import ScannedPDFUnsupportedError

    raw = FormatRegistry.build_input("r1", "t.pdf", "pdf", make_pdf(LINES))
    with pytest.raises(ScannedPDFUnsupportedError, match="OCR"):
        await FormatRegistry([PdfParser()]).parse(raw, make_pdf(LINES))  # ~39 palabras/pagina < 150


def test_markdown_conversion_joins_wrapped_refs():
    md = pdf_text_to_markdown(["References\n[1] A. B. (2020). Title\nwrapped. Journal.\n[2] C. D. (2019). T2."])
    assert md.count("[1]") == 1 and "Title wrapped." in md


def _client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_lookup_detects_retraction_crossref():
    def h(req):
        if "api.crossref.org/works/10.1001/x" in str(req.url):
            return httpx.Response(200, json={"message": {
                "DOI": "10.1001/x", "title": ["T"], "author": [{"family": "Old", "given": "P"}],
                "issued": {"date-parts": [[2015]]}, "update-to": [{"type": "retraction"}]}})
        return httpx.Response(404)
    lk = CrossrefOpenAlexLookup(_client(h), backoff=0)
    w = await lk.by_identifier("https://doi.org/10.1001/X")
    assert w.integrity == "retracted" and w.year == 2015 and w.authors == ["Old, P"]


async def test_lookup_openalex_fallback_and_retry_and_search():
    calls = {"n": 0}
    def h(req):
        u = str(req.url)
        if "crossref" in u and "/works/10.1002/y" in u:
            return httpx.Response(404)
        if "openalex.org/works/doi:10.1002/y" in u:
            calls["n"] += 1
            if calls["n"] == 1:
                return httpx.Response(503)
            return httpx.Response(200, json={"doi": "https://doi.org/10.1002/y", "title": "Y", "publication_year": 2020,
                                             "is_retracted": True, "authorships": [{"author": {"display_name": "A B"}}]})
        if "crossref" in u and "query.bibliographic" in u:
            return httpx.Response(200, json={"message": {"items": []}})
        if "openalex.org/works?" in u:
            return httpx.Response(200, json={"results": [{"doi": None, "id": "https://openalex.org/W1", "title": "Z",
                                                          "publication_year": 2018, "authorships": []}]})
        return httpx.Response(404)
    lk = CrossrefOpenAlexLookup(_client(h), backoff=0)
    w = await lk.by_identifier("10.1002/y")
    assert w.integrity == "retracted" and w.canonical_id == "10.1002/y" and calls["n"] == 2
    res = await lk.search("Z", None, 2018)
    assert res[0].title == "Z"


async def test_user_agent_generic_and_no_email(monkeypatch):
    monkeypatch.delenv("CULSANS_CONTACT_EMAIL", raising=False)
    lk = CrossrefOpenAlexLookup()
    assert lk._client.headers["User-Agent"] == "culsans-research/0.1"
    await lk._client.aclose()


async def test_abstract_provider():
    def h(req):
        return httpx.Response(200, json={"abstract_inverted_index": {"Hello": [0], "world": [1]}})
    p = OpenAlexAbstractProvider(CrossrefOpenAlexLookup(_client(h), backoff=0))
    got = await p.passages_for("10.1003/z", "q")
    assert got.access_level == "abstract_only" and got.passages == ["Hello world"]
