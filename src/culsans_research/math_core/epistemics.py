"""Dempster-Shafer (con descuento de Shafer), reparto determinista masas->estado y entropia de Shannon.

Dempster-Shafer es el UNICO motor epistemico (v3.1 A1): no hay formula paralela de log-odds bayesianos."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

YAGER_CONFLICT_THRESHOLD = 0.7


@dataclass(frozen=True)
class Mass:
    """Masa de creencia sobre el marco {S, C}: m({S}), m({C}) y m(Omega) (ignorancia)."""

    s: float
    c: float
    omega: float

    def __post_init__(self) -> None:
        if min(self.s, self.c, self.omega) < -1e-9 or abs(self.s + self.c + self.omega - 1.0) > 1e-6:
            raise ValueError(f"masa invalida: {self}")

    @classmethod
    def vacuous(cls) -> Mass:
        return cls(0.0, 0.0, 1.0)

    @property
    def pignistic_support(self) -> float:
        """BetP(S) = m(S) + m(Omega)/2: probabilidad escalar de soporte."""
        return self.s + self.omega / 2.0

    def as_belief_dict(self, conflict_k: float = 0.0) -> dict[str, float]:
        return {"support": self.s, "contradict": self.c, "uncertain": self.omega, "conflict_k": conflict_k}


def discounted_mass(p_s: float, p_c: float, p_u: float, weight: float) -> Mass:
    """Descuento de Shafer con w = credibilidad * relevancia:
    m({S}) = w p_S, m({C}) = w p_C, m(Omega) = 1 - w (p_S + p_C).

    ``p_u`` se acepta por contrato con el LLM pero la masa de ignorancia se deriva (la tercera es residual).
    """
    w = min(1.0, max(0.0, weight))
    tot = p_s + p_c + p_u
    if tot <= 0:
        return Mass.vacuous()
    p_s, p_c = p_s / tot, p_c / tot  # normaliza por si el LLM suma 1 +- tolerancia
    s, c = w * p_s, w * p_c
    return Mass(s, c, max(0.0, 1.0 - s - c))


def conflict(m1: Mass, m2: Mass) -> float:
    return m1.s * m2.c + m1.c * m2.s


def combine_dempster(m1: Mass, m2: Mass) -> tuple[Mass, float]:
    """Regla de Dempster. Devuelve (masa, K). Si K=1 (conflicto total) la regla no esta definida -> error."""
    k = conflict(m1, m2)
    if k >= 1.0 - 1e-12:
        raise ValueError("conflicto total: Dempster indefinido")
    norm = 1.0 - k
    s = (m1.s * m2.s + m1.s * m2.omega + m1.omega * m2.s) / norm
    c = (m1.c * m2.c + m1.c * m2.omega + m1.omega * m2.c) / norm
    return Mass(s, c, max(0.0, 1.0 - s - c)), k


def combine_yager(m1: Mass, m2: Mass) -> tuple[Mass, float]:
    """Variante de Yager: el conflicto K se transfiere a Omega en vez de normalizarse."""
    k = conflict(m1, m2)
    s = m1.s * m2.s + m1.s * m2.omega + m1.omega * m2.s
    c = m1.c * m2.c + m1.c * m2.omega + m1.omega * m2.c
    return Mass(s, c, max(0.0, 1.0 - s - c)), k


def combine(m1: Mass, m2: Mass, threshold: float = YAGER_CONFLICT_THRESHOLD) -> tuple[Mass, float, str]:
    """Dempster, o Yager si K > umbral. Devuelve (masa, K, regla usada)."""
    k = conflict(m1, m2)
    if k > threshold or k >= 1.0 - 1e-12:
        m, k = combine_yager(m1, m2)
        return m, k, "yager"
    m, k = combine_dempster(m1, m2)
    return m, k, "dempster"


# Particion determinista masas -> estado (v3.1 A1). Orden estricto de las reglas.
OMEGA_INSUFFICIENT = 0.55
CONTRADICT_MIN_C = 0.45
CONTRADICT_MARGIN = 0.15
SUPPORT_MIN_S = 0.60
SUPPORT_MAX_C = 0.15


def status_from_mass(m: Mass, has_evidence: bool = True, extreme_conflict: bool = False) -> str:
    """(1) sin evaluaciones con evidencia: unverified; (2) m(Omega)>0.55: insufficient_evidence;
    (3) m(C)>=0.45 y m(C)-m(S)>=0.15: contradicted; (4) m(S)>=0.60 y m(C)<0.15: supported; (5) partially_supported."""
    if not has_evidence:
        return "unverified"
    if m.omega > OMEGA_INSUFFICIENT:
        return "insufficient_evidence"
    if m.c >= CONTRADICT_MIN_C and (m.c - m.s) >= CONTRADICT_MARGIN:
        return "contradicted"
    if m.s >= SUPPORT_MIN_S and m.c < SUPPORT_MAX_C and not extreme_conflict:  # con conflicto extremo (Yager) no se da "supported"
        return "supported"
    return "partially_supported"


def combine_all(masses: Iterable[Mass], threshold: float = YAGER_CONFLICT_THRESHOLD) -> tuple[Mass, float, bool]:
    """Combinacion n-aria EXACTA, independiente del orden de las fuentes.

    Sobre {S, C} la conjuncion sin normalizar de n masas es cerrada:
    m(S) = prod(s_i + w_i) - prod(w_i), m(C) = prod(c_i + w_i) - prod(w_i), m(Omega) = prod(w_i)  (w_i = m_i(Omega)),
    y el conflicto total es K = 1 - [m(S) + m(C) + m(Omega)]. Con K <= umbral se normaliza (Dempster); con K > umbral, el
    conflicto va a Omega (Yager). El cambio de regla depende solo del K total, no del orden (antes: secuencial por pares,
    el resultado dependia del orden en que se combinaban las fuentes). Devuelve (masa, K total, hubo_conflicto_extremo)."""
    ms = list(masses)
    if not ms:
        return Mass.vacuous(), 0.0, False
    p_s = p_c = p_o = 1.0
    for m in ms:
        p_s *= m.s + m.omega
        p_c *= m.c + m.omega
        p_o *= m.omega
    s, c = max(0.0, p_s - p_o), max(0.0, p_c - p_o)
    k = min(1.0, max(0.0, 1.0 - (s + c + p_o)))
    if k > threshold or k >= 1.0 - 1e-12:  # Yager: el conflicto pasa a la ignorancia
        return Mass(s, c, max(0.0, 1.0 - s - c)), k, True
    norm = 1.0 - k
    s, c = s / norm, c / norm
    return Mass(s, c, max(0.0, 1.0 - s - c)), k, False


# ---------------- Entropia ----------------
def shannon_entropy(p: Sequence[float]) -> float:
    """H(p) en bits. Normaliza p; 0*log0 = 0."""
    tot = float(sum(p))
    if tot <= 0:
        return 0.0
    h = 0.0
    for v in p:
        q = v / tot
        if q > 0:
            h -= q * math.log2(q)
    return h


def stance_distribution(
    weights_support: float, weights_partial: float, weights_contra: float, weights_insuf: float
) -> tuple[float, float, float, float]:
    tot = weights_support + weights_partial + weights_contra + weights_insuf
    if tot <= 0:
        return (0.0, 0.0, 0.0, 1.0)
    return (
        weights_support / tot, weights_partial / tot, weights_contra / tot, weights_insuf / tot,
    )


DIVIDED_LITERATURE_BITS = 1.2
