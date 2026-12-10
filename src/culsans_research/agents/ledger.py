"""Libro mayor de evidencia por fuente independiente (v3.1 A1).

* Dentro de un paso: ``collapse_by_document`` conserva UNA masa por ``source_document_key`` (la del pasaje con mayor
  w_i*(p_S+p_C); promedio ponderado si dos pasajes del mismo documento chocan en ``internal_consistency``).
* Entre pasos: ``merge_into_ledger`` anade fuentes nuevas y REEMPLAZA la entrada de una fuente ya vista cuando llega
  una version mejor (texto completo tras abstract). La masa total es la combinacion de las entradas unicas.
"""

from __future__ import annotations

from dataclasses import dataclass

from culsans_research.domain.schemas import MassTriplet
from culsans_research.math_core.epistemics import Mass, combine_all


@dataclass(frozen=True)
class DocMass:
    key: str
    mass: Mass
    weight: float  # w_i = credibilidad * relevancia
    strength: float  # w_i * (p_S + p_C) antes de normalizar
    quality: int = 1


def collapse_by_document(items: list[DocMass], average_on_clash: bool = False) -> dict[str, DocMass]:
    groups: dict[str, list[DocMass]] = {}
    for it in items:
        groups.setdefault(it.key, []).append(it)
    out: dict[str, DocMass] = {}
    for key, grp in groups.items():
        best = max(grp, key=lambda d: d.strength)
        pro = any(d.mass.s > d.mass.c for d in grp)
        con = any(d.mass.c > d.mass.s for d in grp)
        if average_on_clash and len(grp) > 1 and pro and con:
            ws = [d.weight for d in grp]
            if sum(ws) <= 0:
                ws = [1.0] * len(grp)
            tw = sum(ws)
            s = sum(w * d.mass.s for w, d in zip(ws, grp, strict=True)) / tw
            c = sum(w * d.mass.c for w, d in zip(ws, grp, strict=True)) / tw
            out[key] = DocMass(key, Mass(s, c, max(0.0, 1.0 - s - c)), tw / len(grp), best.strength, best.quality)
        else:
            out[key] = best
    return out


def merge_into_ledger(ledger: dict[str, MassTriplet], new: dict[str, DocMass]) -> None:
    for key, d in new.items():
        old = ledger.get(key)
        triplet = MassTriplet(s=d.mass.s, c=d.mass.c, omega=d.mass.omega, quality=d.quality)
        if old is None or d.quality > old.quality or (d.quality == old.quality and (d.mass.s + d.mass.c) >= (old.s + old.c)):
            ledger[key] = triplet


INTERNAL_KEY = "internal_document"
EXTERNAL_SIGNIFICANCE_MIN = 0.15  # la masa externa combinada debe tener m(S)+m(C) >= 0.15 para activar el descuento
INTERNAL_DISCOUNT = 0.7  # (MVP: antes 0.5) descuento de la masa del documento propio en literature_validation/conceptual
EXTERNALLY_VALIDATED_KINDS = ("literature_validation", "conceptual")


def internal_discount_for(kinds: set[str] | list[str]) -> float:
    """Factor aplicado a m(S)/m(C) de las entradas internas: 0.5 si la afirmacion se valida contra la literatura
    (``literature_validation``/``conceptual``): el propio documento no puede validarse a si mismo; 1.0 (sin descuento)
    en internal_consistency/data_check/method_rigor puramente internos."""
    return INTERNAL_DISCOUNT if set(kinds) & set(EXTERNALLY_VALIDATED_KINDS) else 1.0


def ledger_mass(ledger: dict[str, MassTriplet], internal_discount: float = 1.0) -> tuple[Mass, float, bool]:
    """Combinacion de las entradas unicas (orden determinista por clave). Con ``internal_discount`` < 1 y evidencia externa SIGNIFICATIVA
    (masa externa combinada con m(S)+m(C) >= 0.15) la masa interna se descuenta (m(S), m(C) x factor) y el resto pasa a m(Omega): la
    combinacion sigue sumando 1. Sin evidencia externa significativa no hay descuento (el documento propio es la mejor prueba disponible)."""
    ext, _, _ = combine_all(Mass(t.s, t.c, max(0.0, 1.0 - t.s - t.c)) for k, t in sorted(ledger.items()) if k != INTERNAL_KEY)
    has_external = (ext.s + ext.c) >= EXTERNAL_SIGNIFICANCE_MIN  # una evidencia externa debil NO apaga la interna
    masses = []
    for key, t in sorted(ledger.items()):
        s, c = t.s, t.c
        if key == INTERNAL_KEY and internal_discount < 1.0 and has_external:
            s, c = s * internal_discount, c * internal_discount
        masses.append(Mass(s, c, max(0.0, 1.0 - s - c)))
    return combine_all(masses)
