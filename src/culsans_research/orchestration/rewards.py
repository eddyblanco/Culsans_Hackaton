"""Recompensa r_t y feedback al bandit.

r_t = clip01( w_rel*rel + w_nov*useful_nov + w_cred*cred - w_cost*min(1, lat/Lmax + tok/Tmax) )

Mitigacion de reward hacking (riesgo 5): la novedad es *util*: mean(rel_i * nov_i).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class RewardConfig:
    w_rel: float = 0.45
    w_nov: float = 0.35
    w_cred: float = 0.20
    w_cost: float = 0.15
    max_latency_ms: float = 12_000.0  # L_max (v3.1)
    max_tokens: float = 12_000.0  # T_max por paso (v3.1)


def compute_reward(
    relevance: Sequence[float],
    novelty: Sequence[float],
    credibility: Sequence[float],
    latency_ms: float,
    tokens: float,
    cfg: RewardConfig = RewardConfig(),
) -> float:
    if not relevance:
        return 0.0
    n = len(relevance)
    rel = sum(relevance) / n
    useful_nov = sum(r * v for r, v in zip(relevance, novelty, strict=True)) / n
    cred = sum(credibility) / n
    cost = min(1.0, latency_ms / cfg.max_latency_ms + tokens / cfg.max_tokens)
    r = cfg.w_rel * rel + cfg.w_nov * useful_nov + cfg.w_cred * cred - cfg.w_cost * cost
    return min(1.0, max(0.0, r))
