"""Novelty decay y criterios de cierre en orden estricto (Arquitectura v2 §3.1)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

StopReason = Literal["hard_budget", "critical_coverage", "novelty_decay", "premature_starvation", "continue"]


def novelty_decay_index(novelty: Sequence[float], epsilon: float = 0.12, k: int = 3) -> int | None:
    """Primer indice en que hay ``k`` rondas CONSECUTIVAS con novedad < epsilon (None si nunca)."""
    run = 0
    for i, v in enumerate(novelty):
        run = run + 1 if v < epsilon else 0
        if run >= k:
            return i
    return None


def novelty_decay_triggered(novelty: Sequence[float], epsilon: float = 0.12, k: int = 3) -> bool:
    return len(novelty) >= k and all(v < epsilon for v in novelty[-k:])


@dataclass(frozen=True)
class ClaimSnapshot:
    criticality: float
    status: str
    confidence: float
    has_documented_contradiction: bool = False


def critical_coverage_met(
    claims: Sequence[ClaimSnapshot], crit_threshold: float = 0.75, conf_threshold: float = 0.80
) -> bool:
    """Toda afirmacion critica esta verificada (status != unverified) y con confianza >= theta, o es una
    contradiccion documentada. SUPUESTO: 'contradicha y documentada' cuenta como cobertura.
    """
    for c in claims:
        if c.criticality < crit_threshold:
            continue
        if c.status == "unverified":
            return False
        if c.status == "contradicted" and c.has_documented_contradiction:
            continue
        if c.confidence < conf_threshold:
            return False
    return True


@dataclass(frozen=True)
class StopDecision:
    stop: bool
    reason: StopReason
    detail: str


def evaluate_stop(
    *,
    step: int, max_steps: int,
    tokens_used: int, max_tokens: int,
    elapsed_sec: float, max_time_sec: float,
    claims: Sequence[ClaimSnapshot],
    round_novelty: Sequence[float],
    epsilon: float = 0.12, k: int = 3,
    crit_threshold: float = 0.75, conf_threshold: float = 0.80,
    critical_pass_complete: bool = True,
    cost_usd: float = 0.0, max_cost_usd: float | None = None, closing_reserve: float = 0.20,
) -> StopDecision:
    """Criterios en orden estricto: 1) presupuesto duro (pasos, tokens, tiempo, coste con 20% de reserva para el
    cierre), 2) cobertura critica, 3) novelty decay. Mientras ``critical_pass_complete`` sea False (alguna
    afirmacion critica sin evaluar con evidencia), el novelty decay NO puede detener la auditoria."""
    if step >= max_steps:
        return StopDecision(True, "hard_budget", f"step {step} >= max_steps {max_steps}")
    if tokens_used >= max_tokens:
        return StopDecision(True, "hard_budget", f"tokens {tokens_used} >= {max_tokens}")
    if elapsed_sec >= max_time_sec:
        return StopDecision(True, "hard_budget", f"tiempo {elapsed_sec:.0f}s >= {max_time_sec:.0f}s")
    if max_cost_usd is not None and cost_usd >= max_cost_usd * (1.0 - closing_reserve):
        return StopDecision(True, "hard_budget", f"coste ${cost_usd:.3f} >= ${max_cost_usd * (1.0 - closing_reserve):.3f} (reserva de cierre)")
    if claims and critical_coverage_met(claims, crit_threshold, conf_threshold):
        return StopDecision(True, "critical_coverage", "afirmaciones criticas cubiertas")
    if critical_pass_complete and novelty_decay_triggered(round_novelty, epsilon, k):
        return StopDecision(True, "novelty_decay", f"novedad < {epsilon} durante {k} rondas")
    return StopDecision(False, "continue", "")
