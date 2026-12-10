from types import SimpleNamespace as NS

from culsans_research.agents.verifier_synthesizer import _quote_in_passages
from culsans_research.bibliography.cited_work_source import CitedWorkSource
from culsans_research.ports.sources import CitedPassages


def test_quote_must_appear_verbatim_in_passages():
    ev = [NS(content="We find that RoBERTa does not improve sentence embeddings over BERT in any setting.")]
    assert _quote_in_passages("RoBERTa does not improve sentence embeddings over BERT", ev)
    assert not _quote_in_passages("RoBERTa greatly improves sentence embeddings over BERT", ev)
    assert not _quote_in_passages("", ev) and not _quote_in_passages("too short", ev)


class _Prov:
    async def passages_for(self, cid, query, top_k=3):
        return CitedPassages(access_level="full_text", passages=[f"texto de {cid}"])


async def test_cited_work_source_applies_retraction_veto_only_to_retracted_ids():
    src = CitedWorkSource(_Prov())
    cands = await src.fetch_candidates("q", {"canonical_ids": ["a", "b"], "retracted_ids": ["b"]})
    got = {c.extra["canonical_id"]: c.metadata.integrity for c in cands}
    assert got == {"a": "clean", "b": "retracted"}
