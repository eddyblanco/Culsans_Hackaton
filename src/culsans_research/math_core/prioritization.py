"""Scoring de SubQuestions y penalizacion marginal (Arquitectura v2 §3.1).

P(q,t) = (w_c*max_crit + w_u*(1-conf) + w_n*nu_bar) * exp(-eta * low_gain_retries)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class PriorityWeights:
    """Pesos por defecto: SUPUESTO (el doc no los fija); suman 1 para mantener P en [0, 1]."""

    w_crit: float = 0.5
    w_uncertainty: float = 0.3
    w_novelty: float = 0.2
    eta: float = 0.7  # penalizacion exponencial por reintentos de baja ganancia
    tau_min: float = 0.12  # umbral de "baja novedad"
    window: int = 3  # ventana de la media movil de novedad


def mean_novelty(novelty_history: Sequence[float], attempts: int, window: int = 3) -> float:
    """Promedio movil de novedad previa; 1.0 si attempts == 0 (o no hay historial)."""
    if attempts == 0 or not novelty_history:
        return 1.0
    tail = list(novelty_history)[-window:]
    return sum(tail) / len(tail)


def low_gain_retries(novelty_history: Sequence[float], tau_min: float) -> int:
    return sum(1 for v in novelty_history if v < tau_min)


def priority_score(
    claim_criticalities: Sequence[float],
    question_confidence: float,
    novelty_history: Sequence[float],
    attempts: int,
    weights: PriorityWeights = PriorityWeights(),
) -> float:
    if not claim_criticalities:
        raise ValueError("una SubQuestion necesita al menos una afirmacion objetivo")
    base = (
        weights.w_crit * max(claim_criticalities)
        + weights.w_uncertainty * (1.0 - question_confidence)
        + weights.w_novelty * mean_novelty(novelty_history, attempts, weights.window)
    )
    penalty = math.exp(-weights.eta * low_gain_retries(novelty_history, weights.tau_min))
    return max(0.0, min(1.0, base * penalty))
