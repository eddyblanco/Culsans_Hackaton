import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from culsans_research.math_core.ranking import (
    bm25_scores,
    citation_pagerank,
    cosine_matrix,
    mmr_select,
    novelty,
    rank_by_scores,
    rrf,
    tokenize,
)

ids = st.lists(st.integers(0, 30), min_size=1, max_size=15, unique=True)


@given(ids, st.randoms(use_true_random=False))
def test_rrf_bounds_and_determinism(docs, rnd):
    r1 = list(docs); r2 = list(docs); rnd.shuffle(r2)
    out = rrf([r1, r2], k=60)
    assert out == rrf([r1, r2], k=60)
    for _, s in out:
        assert 0 < s <= 2 / 61 + 1e-12


@given(st.lists(st.integers(0, 4500).map(lambda i: i / 100), min_size=3, max_size=12, unique=True))
def test_rrf_invariant_to_monotone_score_transforms(scores):
    keys = list(range(len(scores)))
    bm25_rank = rank_by_scores(keys, scores)
    # transformacion monotona estricta: escala + exp + desplazamiento
    transformed = [np.exp(s / 10.0) * 3 - 5 for s in scores]
    assert rank_by_scores(keys, transformed) == bm25_rank
    cos = [(-1 + 2 * (i * 7 % 11) / 10) for i in keys]
    assert rrf([bm25_rank, rank_by_scores(keys, cos)]) == rrf([rank_by_scores(keys, transformed), rank_by_scores(keys, [c * 0.5 + 0.1 for c in cos])])


def test_rrf_tie_break_is_first_seen():
    out = rrf([["a", "b"], ["b", "a"]])
    assert [d for d, _ in out] == ["a", "b"]  # empate exacto -> primera aparicion


def test_bm25_prefers_exact_rare_terms_like_pvalues():
    docs = [tokenize(t) for t in ["the effect was significant p<0.01 on F1", "general discussion of results", "F1 score improved"]]
    s = bm25_scores(tokenize("p<0.01 F1"), docs)
    assert s.argmax() == 0 and s[1] == 0


@settings(max_examples=40)
@given(st.integers(0, 10_000))
def test_mmr_lambda_one_is_pure_query_similarity(seed):
    rng = np.random.default_rng(seed)
    cands, q = rng.normal(size=(8, 5)), rng.normal(size=5)
    order = mmr_select(cands, q, k=8, lam=1.0)
    sims = cosine_matrix(cands, q)[:, 0]
    assert order == sorted(range(8), key=lambda i: (-sims[i], i))


def test_mmr_lambda_zero_maximizes_distance_and_uses_memory():
    c = np.array([[1, 0], [0.99, 0.1], [0, 1.0]])
    q = np.array([1.0, 0.0])
    assert mmr_select(c, q, 2, lam=0.0, memory_vecs=np.array([[1.0, 0.0]]))[0] == 2  # lo mas lejos de la memoria
    sel = mmr_select(c, q, 2, lam=0.4)
    assert sel[0] == 0 and sel[1] == 2  # el casi-clon se salta por redundancia


def test_novelty_of_exact_clone_is_zero():
    mem = np.random.default_rng(0).normal(size=(5, 8))
    assert abs(novelty(mem[2], mem)) < 1e-6
    assert novelty(mem[0], None) == 1.0
    assert 0.0 <= novelty(np.random.default_rng(1).normal(size=8), mem) <= 1.0


def test_pagerank_sums_to_one_and_ranks_seminal_work():
    edges = [("p1", "seminal"), ("p2", "seminal"), ("p3", "seminal"), ("seminal", "old"), ("p1", "p2")]
    pr = citation_pagerank(edges)
    assert abs(sum(pr.values()) - 1.0) < 1e-8
    assert max(pr, key=pr.get) in {"seminal", "old"}
    assert pr["seminal"] > pr["p3"]
    assert citation_pagerank([]) == {}
