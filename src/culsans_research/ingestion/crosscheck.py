"""Comprobaciones deterministas (sin LLM) entre secciones del propio documento.

``numeric_mismatches``: dos frases casi iguales en secciones distintas (p. ej. eficiencia y conclusiones) que citan porcentajes
distintos ("~55 % mas rapido que USE" vs "~69 %"). Una discrepancia asi se registra como contradiccion formal sin gastar tokens y sin
depender de que la afirmacion se evalue o de que las tablas se hayan leido bien (corrida real: E1 se detecto en 3 de 4 corridas)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from culsans_research.domain.schemas import ContradictionRecord
from culsans_research.domain.state import ResearchRunState
from culsans_research.tracing import TraceRecorder

_PCT = re.compile(r"(?<![\d.])(\d{1,3}(?:[.,]\d+)?)\s*%")
_SENT = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"[a-záéíóúñ]{4,}")
MIN_JACCARD = 0.45
MIN_SHARED_WORDS = 5
MAX_RECORDS = 5


@dataclass(frozen=True)
class _Sent:
    segment_id: str
    text: str
    nums: tuple[str, ...]
    words: frozenset[str]


def _sentences(state: ResearchRunState) -> list[_Sent]:
    out: list[_Sent] = []
    for seg in sorted(state.segments.values(), key=lambda s: s.order_index):
        if seg.content_type != "prose":
            continue
        for snt in _SENT.split(re.sub(r"\s+", " ", seg.text)):
            nums = tuple(m.group(1).replace(",", ".") for m in _PCT.finditer(snt))
            words = frozenset(_WORD.findall(_PCT.sub(" ", snt.lower())))
            if nums and len(words) >= MIN_SHARED_WORDS:
                out.append(_Sent(seg.segment_id, snt.strip(), nums, words))
    return out


def find_numeric_mismatches(sents: list[_Sent]) -> list[tuple[_Sent, _Sent, list[tuple[str, str]]]]:
    found = []
    seen: set[frozenset] = set()
    for i, a in enumerate(sents):
        for b in sents[i + 1:]:
            if a.segment_id == b.segment_id or len(a.nums) != len(b.nums) or a.nums == b.nums:
                continue
            shared = a.words & b.words
            if len(shared) < MIN_SHARED_WORDS or len(shared) / len(a.words | b.words) < MIN_JACCARD:
                continue
            diff = [(x, y) for x, y in zip(a.nums, b.nums, strict=True) if x != y]
            if not 1 <= len(diff) <= 2 or len(diff) == len(a.nums) and len(a.nums) > 2:
                continue
            key = frozenset(tuple(sorted(d)) for d in diff)
            if key in seen:
                continue
            seen.add(key)
            found.append((a, b, diff))
    return found[:MAX_RECORDS]


def check_numeric_consistency(state: ResearchRunState, tracer: TraceRecorder) -> list[ContradictionRecord]:
    """Registra como ``internal_inconsistency`` (severidad media) las cifras porcentuales que difieren entre dos secciones."""
    records: list[ContradictionRecord] = []
    with tracer.span("ingestion", "numeric_crosscheck", "verify", step=0, caused_by=state.last_stage_event_id) as sp:
        for a, b, diff in find_numeric_mismatches(_sentences(state)):
            claim = next((c for c in state.claims.values() if {a.segment_id, b.segment_id} & set(c.supporting_segment_ids)), None)
            desc = (f"Cifras distintas para lo mismo en dos secciones: {', '.join(f'{x} % vs {y} %' for x, y in diff)}. "
                    f"A: «{a.text[:160]}» / B: «{b.text[:160]}»")
            rec = ContradictionRecord(
                run_id=state.run_id, claim_id=claim.claim_id if claim else None, scope="internal_inconsistency", severity="medium",
                description=desc, side_a_ref=a.segment_id, side_b_ref=b.segment_id, created_by_event_id=sp.event_id)
            state.contradictions[rec.contradiction_id] = rec
            records.append(rec)
        sp.set_outputs(*[r.contradiction_id for r in records])
        sp.metric("n_numeric_mismatches", float(len(records)))
        sp.summarize(f"{len(records)} discrepancias numericas entre secciones (determinista)")
        if records:
            sp.warn()
    state.last_stage_event_id = tracer.last_event_id
    return records
