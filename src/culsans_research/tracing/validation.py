"""Invariantes del DAG de trazabilidad (Arquitectura v2 §5.2)."""

from __future__ import annotations

from collections.abc import Iterable

from culsans_research.domain.schemas import TraceEvent


class TraceIntegrityError(ValueError):
    pass


def validate_trace_dag(events: Iterable[TraceEvent]) -> None:
    """Exige: ids unicos, padres existentes, sin ciclos, una unica raiz (ingestion) y grafo conexo."""
    evs = list(events)
    by_id = {e.event_id: e for e in evs}
    if len(by_id) != len(evs):
        raise TraceIntegrityError("event_id duplicado")
    roots = [e for e in evs if e.caused_by_event_id is None]
    if len(roots) != 1:
        raise TraceIntegrityError(f"se esperaba 1 raiz, hay {len(roots)}")
    if roots[0].agent != "ingestion":
        raise TraceIntegrityError("la raiz debe ser un evento de ingestion")
    for e in evs:
        if e.caused_by_event_id is not None and e.caused_by_event_id not in by_id:
            raise TraceIntegrityError(f"{e.event_id}: padre inexistente {e.caused_by_event_id}")
    # Como cada evento tiene un solo padre, "sin ciclos y conexo" equivale a que todo
    # nodo alcance la raiz subiendo por los padres.
    root_id = roots[0].event_id
    for e in evs:
        seen: set[str] = set()
        cur: str | None = e.event_id
        while cur is not None:
            if cur in seen:
                raise TraceIntegrityError(f"ciclo detectado en {cur}")
            seen.add(cur)
            cur = by_id[cur].caused_by_event_id
        if root_id not in seen:
            raise TraceIntegrityError(f"{e.event_id} no alcanza la raiz")


def event_precedes(events: Iterable[TraceEvent], earlier_id: str, later_id: str) -> bool:
    """True si ``earlier_id`` es ancestro causal de ``later_id``."""
    by_id = {e.event_id: e for e in events}
    cur = by_id[later_id].caused_by_event_id
    while cur is not None:
        if cur == earlier_id:
            return True
        cur = by_id[cur].caused_by_event_id
    return False
