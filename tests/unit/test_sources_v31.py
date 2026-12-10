"""v3.1 A2: cache SQLite, corpus OpenAlex/S2/Crossref, cascada de texto completo y Tavily (httpx.MockTransport)."""

import json

import httpx
import pytest

from culsans_research.adapters.cache import BibCache
from culsans_research.adapters.http import CachedHttp, HttpUnavailable, user_agent
from culsans_research.adapters.sources.cited_work import CascadeCitedWorkProvider, jats_to_text
from culsans_research.adapters.sources.corpus import (
    ExternalCorpusUnavailableError,
    OpenAlexCorpusSource,
    WebSearchSource,
    extract_keywords,
)
from culsans_research.adapters.sources.internal import (
    DatasetTableSource,
    InternalSegmentSource,
    extract_numbers,
)
from culsans_research.domain.schemas import DocumentSegment


def http(handler, cache=None, retries=2):
    return CachedHttp(httpx.AsyncClient(transport=httpx.MockTransport(handler)), cache, retries=retries, wait_base=0)


OA = {"results": [
    {"id": "https://openalex.org/W1", "doi": "https://doi.org/10.1/AAA", "title": "Deep latency models",
     "type": "article", "publication_year": 2022, "cited_by_count": 5, "is_retracted": False,
     "abstract_inverted_index": {"Latency": [0], "dropped": [1], "by": [2], "30%": [3]},
     "primary_location": {"source": {"type": "journal", "issn_l": "1111-2222"}}, "locations": []},
    {"id": "https://openalex.org/W2", "doi": None, "title": "A blog on latency", "type": "other",
     "abstract_inverted_index": None, "primary_location": {"source": {}}, "locations": []},
]}


def test_keywords_are_english_technical_terms_without_noise():
    kws = extract_keywords("El estudio demuestra que latency reduction in neural networks (see Fig. 3), we propose!")
    assert 3 <= len(kws) <= 6 and all(k.isascii() and k.replace("-", "").isalnum() for k in kws)
    assert "demuestra" not in kws and "propose" not in kws and "estudio" not in kws
    assert "latency" in kws and "neural" in kws


def test_user_agent_has_no_personal_data_unless_env(monkeypatch):
    monkeypatch.delenv("CULSANS_CONTACT_EMAIL", raising=False)
    assert "mailto" not in user_agent()
    monkeypatch.setenv("CULSANS_CONTACT_EMAIL", "a@b.org")
    assert "mailto:a@b.org" in user_agent()


async def test_openalex_primary_params_and_candidates(monkeypatch):
    monkeypatch.delenv("CULSANS_CONTACT_EMAIL", raising=False)
    seen = {}

    def h(req: httpx.Request):
        seen["url"], seen["params"] = req.url.host, dict(req.url.params)
        return httpx.Response(200, json=OA)

    src = OpenAlexCorpusSource(http(h))
    cands = await src.fetch_candidates("q", {"keywords_text": "latency reduction neural networks"}, 15)
    assert seen["url"] == "api.openalex.org" and seen["params"]["per_page"] == "15" and "mailto" not in seen["params"]
    assert len(cands) == 2 and cands[0].locator == "10.1/aaa" and cands[0].extra["access_level"] == "abstract_only"
    assert cands[0].metadata.tier == "indexed_journal" and cands[0].metadata.abstract_only
    assert cands[1].metadata.tier == "general_web"


async def test_corpus_switches_to_semantic_scholar_then_crossref_then_raises():
    calls = []

    def h(req):
        calls.append(req.url.host)
        if req.url.host == "api.openalex.org":
            return httpx.Response(503)
        if req.url.host == "api.semanticscholar.org":
            return httpx.Response(200, json={"data": [{"paperId": "p1", "title": "T", "abstract": "A", "externalIds": {"DOI": "10.2/b"}, "venue": "V"}]})
        return httpx.Response(500)

    c = await OpenAlexCorpusSource(http(h, retries=1)).fetch_candidates("q", {"keywords": ["latency", "model", "network"]}, 15)
    assert calls[0] == "api.openalex.org" and calls[-1] == "api.semanticscholar.org" and c[0].locator == "10.2/b"

    def h2(req):
        if req.url.host == "api.crossref.org":
            return httpx.Response(200, json={"message": {"items": [{"DOI": "10.3/C", "title": ["CT"], "type": "journal-article",
                                                                      "abstract": "<jats:p>Abs</jats:p>"}]}})
        return httpx.Response(429)

    c2 = await OpenAlexCorpusSource(http(h2, retries=1)).fetch_candidates("q", {"keywords": ["latency", "model", "network"]}, 15)
    assert c2[0].locator == "10.3/c" and "Abs" in c2[0].content

    with pytest.raises(ExternalCorpusUnavailableError):  # todo cae: nunca se simula haber contrastado
        await OpenAlexCorpusSource(http(lambda r: httpx.Response(500), retries=1)).fetch_candidates(
            "q", {"keywords": ["latency", "model", "network"]}, 15)


async def test_retries_are_exponential_and_bounded():
    n = {"c": 0}

    def h(req):
        n["c"] += 1
        return httpx.Response(503)

    with pytest.raises(HttpUnavailable):
        await http(h, retries=2).get_json("https://x.test/a")
    assert n["c"] == 3  # 1 intento + 2 reintentos


async def test_cache_hit_ttl_and_lru(tmp_path):
    cache = BibCache(tmp_path / "c.sqlite", ttl=100, max_bytes=60)
    n = {"c": 0}

    def h(req):
        n["c"] += 1
        return httpx.Response(200, json={"a": 1})

    cli = http(h, cache)
    await cli.get_json("https://x.test/a", {"q": 1})
    await cli.get_json("https://x.test/a", {"q": 1})
    assert n["c"] == 1  # segunda vez: cache
    cache.set("old", b"x", now=0.0)
    assert cache.get("old", now=500.0) is None  # TTL vencido
    cache.set("k1", b"a" * 40, now=1.0)
    cache.set("k2", b"b" * 40, now=2.0)  # excede 60 bytes -> expulsa el menos reciente (LRU)
    assert cache.get("k1", now=3.0) is None and cache.get("k2", now=3.0) is not None
    assert cache.total_bytes() <= 60 + 40


async def test_tavily_only_with_key(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    assert WebSearchSource.from_env(http(lambda r: httpx.Response(200, json={}))) is None
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    body = {}

    def h(req):
        body.update(json.loads(req.content))
        assert req.headers["authorization"] == "Bearer tvly-test"
        return httpx.Response(200, json={"results": [{"url": "https://blog.x/p?utm=1", "title": "Post", "content": "text"}]})

    src = WebSearchSource.from_env(http(h))
    out = await src.fetch_candidates("q", {"keywords": ["latency", "model", "network"]}, 8)
    assert body["max_results"] == 8 and out[0].document_key == "https://blog.x/p" and out[0].metadata.tier == "general_web"


def test_jats_extraction():
    xml = "<article><body><sec><p>Hello <b>world</b>.</p><p>Second paragraph.</p></sec></body></article>"
    assert jats_to_text(xml) == "Hello world.\n\nSecond paragraph.".replace("\n\n", " ")


LONG = ("Results show a latency of 12 ms with p = 0.14 in the treated group. " * 40)


async def test_cited_work_cascade_europepmc_then_abstract_fallback():
    def h(req: httpx.Request):
        u = str(req.url)
        if "openalex.org" in u:
            return httpx.Response(200, json={"abstract_inverted_index": {"Short": [0], "abstract": [1]}, "ids": {}, "locations": []})
        if "europepmc/webservices/rest/search" in u:
            return httpx.Response(200, json={"resultList": {"result": [{"pmcid": "PMC123"}]}})
        if "fullTextXML" in u:
            return httpx.Response(200, text=f"<article><body><p>{LONG}</p></body></article>")
        return httpx.Response(404)

    prov = CascadeCitedWorkProvider(http(h), email=None)
    got = await prov.passages_for("10.1/aaa", "latency p value", 15)
    assert got.access_level == "full_text" and 1 <= len(got.passages) <= 15

    def h_fail(req):
        u = str(req.url)
        if "openalex.org" in u:
            return httpx.Response(200, json={"abstract_inverted_index": {"Short": [0], "abstract": [1]}, "ids": {}, "locations": []})
        return httpx.Response(503)

    got2 = await CascadeCitedWorkProvider(http(h_fail, retries=1), email=None).passages_for("10.1/aaa", "q")
    assert got2.access_level == "abstract_only" and got2.passages == ["Short abstract"]

    got3 = await CascadeCitedWorkProvider(http(lambda r: httpx.Response(404)), email=None).passages_for("10.1/zzz", "q")
    assert got3.access_level == "unavailable" and got3.passages == []


def seg(i, ctype, text):
    return DocumentSegment(document_id="d", order_index=i, content_type=ctype, text=text)


async def test_local_arms_split_prose_from_tables_and_extract_numbers():
    segs = [seg(0, "prose", "Latency fell 40% in treated patients."), seg(1, "table", "| arm | N |\n| ctrl | 200 |"),
            seg(2, "equation", "$$ y = 0.5x $$")]
    prose = await InternalSegmentSource(segs).fetch_candidates("latency", {}, 30)
    tables = await DatasetTableSource(segs).fetch_candidates("N 200", {}, 30)
    assert [c.locator for c in prose] == [segs[0].segment_id]
    assert {c.locator for c in tables} == {segs[1].segment_id, segs[2].segment_id}
    assert any("Valores numericos" in c.content for c in tables)
    assert extract_numbers("N = 200, acc: 91.5%")["pairs"] == ["N=200", "acc=91.5%"]
