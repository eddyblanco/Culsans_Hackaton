"""BM25, coseno, RRF, MMR, novedad marginal y PageRank de citas."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Hashable, Mapping, Sequence
from typing import TypeVar

import numpy as np

K = TypeVar("K", bound=Hashable)

_TOKEN = re.compile(r"[\w\.\-%]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Tokenizador que conserva p-valores, siglas y numeros ('p<0.05', 'F1', '12.5%')."""
    return [t for t in _TOKEN.findall(text.lower()) if t.strip(".-")]


def bm25_scores(
    query_tokens: Sequence[str], docs_tokens: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75
) -> np.ndarray:
    n = len(docs_tokens)
    if n == 0:
        return np.zeros(0)
    lens = np.array([len(d) for d in docs_tokens], dtype=float)
    avgdl = lens.mean() if lens.mean() > 0 else 1.0
    df: Counter[str] = Counter()
    for d in docs_tokens:
        df.update(set(d))
    scores = np.zeros(n)
    for i, d in enumerate(docs_tokens):
        tf = Counter(d)
        for q in set(query_tokens):
            if q not in tf:
                continue
            idf = math.log(1.0 + (n - df[q] + 0.5) / (df[q] + 0.5))
            f = tf[q]
            scores[i] += idf * f * (k1 + 1.0) / (f + k1 * (1.0 - b + b * lens[i] / avgdl))
    return scores


def cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Similitud coseno por pares entre filas de ``a`` (m,d) y ``b`` (n,d). Vectores nulos -> 0."""
    a = np.atleast_2d(np.asarray(a, dtype=float))
    b = np.atleast_2d(np.asarray(b, dtype=float))
    na = np.linalg.norm(a, axis=1, keepdims=True)
    nb = np.linalg.norm(b, axis=1, keepdims=True)
    na[na == 0] = 1.0
    nb[nb == 0] = 1.0
    return (a / na) @ (b / nb).T


def rank_by_scores(ids: Sequence[K], scores: Sequence[float]) -> list[K]:
    """Orden descendente por score; desempate determinista por posicion original."""
    order = sorted(range(len(ids)), key=lambda i: (-float(scores[i]), i))
    return [ids[i] for i in order]


def rrf(rankings: Sequence[Sequence[K]], k: int = 60) -> list[tuple[K, float]]:
    """Reciprocal Rank Fusion. Solo usa rangos -> invariante a transformaciones monotonas de los scores.

    Desempate determinista: mayor score, luego primera aparicion.
    """
    score: dict[K, float] = {}
    first_seen: dict[K, int] = {}
    for ranking in rankings:
        for pos, doc in enumerate(ranking, start=1):
            score[doc] = score.get(doc, 0.0) + 1.0 / (k + pos)
            first_seen.setdefault(doc, len(first_seen))
    return sorted(score.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))


def novelty(vec: np.ndarray, memory: np.ndarray | None) -> float:
    """nov(d) = 1 - max_m cos(v_d, v_m) en [0, 1]; 1.0 si la memoria esta vacia."""
    if memory is None or len(memory) == 0:
        return 1.0
    sim = float(cosine_matrix(vec, memory).max())
    return float(min(1.0, max(0.0, 1.0 - sim)))


def mmr_select(
    cand_vecs: np.ndarray,
    query_vec: np.ndarray,
    k: int,
    lam: float = 0.7,
    memory_vecs: np.ndarray | None = None,
) -> list[int]:
    """Seleccion greedy MMR: argmax lam*sim(d,q) - (1-lam)*max_{s in S u M_prev} sim(d,s).

    Con lam=1 el orden es exactamente el de similitud a la consulta (desempate por indice).
    """
    cand_vecs = np.atleast_2d(np.asarray(cand_vecs, dtype=float))
    n = len(cand_vecs)
    if n == 0 or k <= 0:
        return []
    sim_q = cosine_matrix(cand_vecs, np.atleast_2d(query_vec))[:, 0]
    sim_cc = cosine_matrix(cand_vecs, cand_vecs)
    sim_mem = (
        cosine_matrix(cand_vecs, memory_vecs).max(axis=1)
        if memory_vecs is not None and len(memory_vecs) > 0
        else np.full(n, -np.inf)
    )
    selected: list[int] = []
    remaining = list(range(n))
    while remaining and len(selected) < min(k, n):
        best_i, best_val = -1, -np.inf
        for i in remaining:
            red = sim_mem[i]
            if selected:
                red = max(red, sim_cc[i, selected].max())
            penalty = 0.0 if np.isneginf(red) else red
            val = lam * sim_q[i] - (1.0 - lam) * penalty
            if val > best_val + 1e-12:
                best_i, best_val = i, val
        selected.append(best_i)
        remaining.remove(best_i)
    return selected


def citation_pagerank(
    edges: Sequence[tuple[str, str]], damping: float = 0.85, tol: float = 1e-10, max_iter: int = 200
) -> dict[str, float]:
    """PageRank por iteracion de potencia sobre aristas (citante -> citado). Suma 1; maneja nodos colgantes."""
    nodes = sorted({n for e in edges for n in e})
    if not nodes:
        return {}
    idx = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)
    out: list[set[int]] = [set() for _ in range(n)]
    for u, v in edges:
        if u != v:
            out[idx[u]].add(idx[v])
    pr = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        new = np.full(n, (1.0 - damping) / n)
        dangling = sum(pr[i] for i in range(n) if not out[i])
        new += damping * dangling / n
        for i in range(n):
            for j in out[i]:
                new[j] += damping * pr[i] / len(out[i])
        if np.abs(new - pr).sum() < tol:
            pr = new
            break
        pr = new
    return {nodes[i]: float(pr[i]) for i in range(n)}


def normalize_minmax(values: Mapping[K, float]) -> dict[K, float]:
    if not values:
        return {}
    lo, hi = min(values.values()), max(values.values())
    if hi - lo < 1e-15:
        return {k: 0.0 for k in values}
    return {k: (v - lo) / (hi - lo) for k, v in values.items()}
