"""Thompson Sampling Beta-Bernoulli (descontado y contextual) y UCB1 (descontado opcional).

Implementan ``BanditPolicyPort``. Todo el azar sale de un ``np.random.Generator`` inyectado.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def _clip01(x: float) -> float:
    return min(1.0, max(0.0, float(x)))


class ThompsonBandit:
    """Thompson Sampling con decaimiento ``gamma`` hacia el prior uniforme Beta(1,1).

    * gamma por defecto 0.93 => horizonte efectivo H_eff = 1/(1-gamma) = 14.29 pasos (v3.1).
    * ``gamma=1.0`` -> Thompson basico (estacionario).
    * ``gamma<1``  -> Discounted TS (no estacionario).
    * El contexto es ``context_key`` (por defecto ``inquiry_kind``): hay un Beta por (contexto, brazo).
    * ``priors[(contexto, brazo)] = (alpha, beta)`` permite priors informados.
    * ``explore_floor``: alpha, beta >= floor; evita extinguir fuentes (riesgo 5 del doc).
    """

    def __init__(
        self,
        rng: np.random.Generator,
        gamma: float = 0.93,
        priors: Mapping[tuple[str, str], tuple[float, float]] | None = None,
        context_key: str = "inquiry_kind",
        explore_floor: float = 1.0,
        exploration_bonus: float = 0.50,
    ) -> None:
        if not 0.0 < gamma <= 1.0:
            raise ValueError("gamma debe estar en (0, 1]")
        self.rng = rng
        self.gamma = gamma
        self.priors = dict(priors or {})
        self.context_key = context_key
        self.explore_floor = explore_floor
        self.exploration_bonus = exploration_bonus
        self.total_pulls: dict[str, int] = {}
        self._params: dict[tuple[str, str], list[float]] = {}

    @property
    def algorithm(self) -> str:
        if self.gamma < 1.0:
            return "contextual_thompson" if self.context_key else "discounted_thompson"
        return "thompson_sampling"

    def _ctx(self, context: Mapping[str, Any]) -> str:
        return str(context.get(self.context_key, "_"))

    def _get(self, ctx: str, arm: str) -> list[float]:
        key = (ctx, arm)
        if key not in self._params:
            a, b = self.priors.get(key, (1.0, 1.0))
            self._params[key] = [float(a), float(b)]
        return self._params[key]

    def params(self, context: Mapping[str, Any], arm: str) -> tuple[float, float]:
        a, b = self._get(self._ctx(context), arm)
        return a, b

    def select_arm(
        self, available_sources: Sequence[str], context: Mapping[str, Any]
    ) -> tuple[str, dict[str, float]]:
        if not available_sources:
            raise ValueError("no hay fuentes disponibles")
        ctx = self._ctx(context)
        # Bono de exploracion: +0.50 sobre theta_a de toda fuente permitida aun sin ninguna jugada
        scores = {
            arm: float(self.rng.beta(*self._get(ctx, arm)))
            + (self.exploration_bonus if self.total_pulls.get(arm, 0) == 0 else 0.0)
            for arm in available_sources
        }
        # desempate determinista por nombre
        best = max(sorted(scores), key=lambda a: scores[a])
        return best, scores

    def update(self, source_id: str, reward: float, context: Mapping[str, Any]) -> None:
        r = _clip01(reward)
        ctx = self._ctx(context)
        self.total_pulls[source_id] = self.total_pulls.get(source_id, 0) + 1
        self._get(ctx, source_id)
        # decaimiento hacia Beta(1,1) de todos los brazos del contexto, antes de actualizar
        for (c, _arm), ab in self._params.items():
            if c != ctx:
                continue
            ab[0] = max(self.explore_floor, 1.0 + self.gamma * (ab[0] - 1.0))
            ab[1] = max(self.explore_floor, 1.0 + self.gamma * (ab[1] - 1.0))
        ab = self._params[(ctx, source_id)]
        ab[0] += r
        ab[1] += 1.0 - r


class UCB1Bandit:
    """UCB1 con descuento opcional (``gamma=1`` = UCB1 clasico). Determinista."""

    def __init__(self, gamma: float = 1.0, c: float = math.sqrt(2.0), context_key: str = "inquiry_kind") -> None:
        if not 0.0 < gamma <= 1.0:
            raise ValueError("gamma debe estar en (0, 1]")
        self.gamma, self.c, self.context_key = gamma, c, context_key
        self._n: dict[tuple[str, str], float] = {}
        self._sum: dict[tuple[str, str], float] = {}

    @property
    def algorithm(self) -> str:
        return "ucb1"

    def _ctx(self, context: Mapping[str, Any]) -> str:
        return str(context.get(self.context_key, "_"))

    def select_arm(
        self, available_sources: Sequence[str], context: Mapping[str, Any]
    ) -> tuple[str, dict[str, float]]:
        if not available_sources:
            raise ValueError("no hay fuentes disponibles")
        ctx = self._ctx(context)
        total = sum(self._n.get((ctx, a), 0.0) for a in available_sources)
        scores: dict[str, float] = {}
        for arm in sorted(available_sources):
            n = self._n.get((ctx, arm), 0.0)
            if n <= 0.0:
                scores[arm] = float("inf")  # fuerza probar cada brazo una vez
            else:
                mean = self._sum[(ctx, arm)] / n
                scores[arm] = mean + self.c * math.sqrt(math.log(max(total, 1.0) + 1.0) / n)
        best = max(sorted(scores), key=lambda a: scores[a])
        # los scores infinitos no son serializables a JSON: se reemplazan por un valor grande
        return best, {a: (1e9 if math.isinf(s) else s) for a, s in scores.items()}

    def update(self, source_id: str, reward: float, context: Mapping[str, Any]) -> None:
        ctx = self._ctx(context)
        for key in list(self._n):
            if key[0] == ctx:
                self._n[key] *= self.gamma
                self._sum[key] *= self.gamma
        k = (ctx, source_id)
        self._n[k] = self._n.get(k, 0.0) + 1.0
        self._sum[k] = self._sum.get(k, 0.0) + _clip01(reward)
