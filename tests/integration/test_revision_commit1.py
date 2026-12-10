import numpy as np

from culsans_research.adapters.llm.mock import HashEmbedder
from culsans_research.adapters.vector.memory import InMemoryNumpyIndex
from culsans_research.bibliography.cited_work_source import CitedWorkSource
from culsans_research.domain.state import Budget
from culsans_research.math_core.bandits import ThompsonBandit
from culsans_research.orchestration.engine import CulsansEngine
from tests.integration.fakes import DOC, FakeCitedProvider, FakeLookup, build_llm
from tests.integration.test_v31_engine import EmptySource


class CountingBandit(ThompsonBandit):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.updates = 0

    def update(self, *a, **k):
        self.updates += 1
        return super().update(*a, **k)


def _engine(bandit):
    return CulsansEngine(
        llm=build_llm(), embedder=HashEmbedder(), index=InMemoryNumpyIndex(), bandit=bandit,
        external_sources={"cited_work_fulltext": CitedWorkSource(FakeCitedProvider()), "academic_corpus": EmptySource()},
        lookup=FakeLookup(), budget=Budget(max_steps=14))


async def test_bandit_is_updated_once_per_decision_with_a_reward():
    bandit = CountingBandit(np.random.default_rng(0), gamma=0.93)
    state, _, _ = await _engine(bandit).run(DOC, "p.md", "markdown", run_id="r_once")
    rewarded = [d for d in state.routing_decisions.values() if d.reward_assigned is not None]
    assert bandit.updates == len(rewarded)  # ninguna decision recibe dos actualizaciones


async def test_segments_and_planner_events_are_traceable():
    state, _, tracer = await _engine(ThompsonBandit(np.random.default_rng(0), gamma=0.93)).run(
        DOC, "p.md", "markdown", run_id="r_trace")
    assert state.segments and all(s.created_by_event_id for s in state.segments.values())
    ids = {e.event_id for e in tracer.events}
    assert all(s.created_by_event_id in ids for s in state.segments.values())
    bandit_events = [e for e in tracer.events if e.agent == "planner_router"]
    assert bandit_events and max(e.step for e in bandit_events) > 0  # ya no quedan todos en step=0


def test_hash_embedder_uses_signed_hashing():
    import asyncio
    v = asyncio.run(HashEmbedder(dim=8).embed(["alpha beta gamma delta epsilon zeta eta theta"]))[0]
    assert (v < 0).any() and (v > 0).any()


async def test_scope_mismatch_evidence_does_not_support_claims():
    def eng(scope):
        return CulsansEngine(
            llm=build_llm(scope_match=scope), embedder=HashEmbedder(), index=InMemoryNumpyIndex(),
            bandit=ThompsonBandit(np.random.default_rng(0), gamma=0.93),
            external_sources={"cited_work_fulltext": CitedWorkSource(FakeCitedProvider())}, lookup=FakeLookup(),
            budget=Budget(max_steps=14))
    full, _, _ = await eng("full").run(DOC, "p.md", "markdown", run_id="r_full")
    mism, _, _ = await eng("mismatch").run(DOC, "p.md", "markdown", run_id="r_mism")
    conf = lambda st: sum(c.current_confidence for c in st.claims.values())
    assert conf(mism) < conf(full)
    assert not any(c.verification_status == "supported" for c in mism.claims.values())
