"""Metricas de la golden suite (v3.1 A7) y umbrales de aprobacion.

precision (contradicciones criticas) >= 0.80 | recall (errores sembrados) >= 0.75 | falsos fantasma en literatura gris <= 0.05 | ECE <= 0.15
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

MIN_ECE_SAMPLES = 10  # con menos afirmaciones determinantes el ECE no es estadisticamente significativo: no se evalua
THRESHOLDS = {"precision": 0.80, "recall": 0.75, "gray_false_ghost_rate": 0.05, "ece": 0.15}


def expected_calibration_error(probs: list[float], outcomes: list[bool], n_bins: int = 10) -> float:
    """ECE = sum_b (|B_b| / n) * |acc(B_b) - conf(B_b)|."""
    if not probs:
        return 0.0
    bins: dict[int, list[tuple[float, bool]]] = {}
    for p, o in zip(probs, outcomes, strict=True):
        bins.setdefault(min(n_bins - 1, int(p * n_bins)), []).append((p, o))
    n = len(probs)
    return sum(len(b) / n * abs(sum(o for _, o in b) / len(b) - sum(p for p, _ in b) / len(b)) for b in bins.values())


@dataclass
class GoldenReport:
    precision: float
    recall: float
    gray_false_ghost_rate: float
    ece: float
    n_predictions: int = 0
    n_seeded: int = 0
    n_detected: int = 0
    n_gray: int = 0
    n_ece: int = 0
    detections: dict[str, bool] = field(default_factory=dict)

    @property
    def ece_evaluated(self) -> bool:
        return self.n_ece >= MIN_ECE_SAMPLES

    def passes(self, thresholds: dict[str, float] | None = None) -> dict[str, bool]:
        t = thresholds or THRESHOLDS
        return {"precision": self.precision >= t["precision"], "recall": self.recall >= t["recall"],
                "gray_false_ghost_rate": self.gray_false_ghost_rate <= t["gray_false_ghost_rate"], "ece": (not self.ece_evaluated) or self.ece <= t["ece"]}

    def all_pass(self) -> bool:
        return all(self.passes().values())


def _seg_text(state, ref: str) -> str:
    s = state.segments.get(ref)
    return s.text if s else ""


def _marker_matches(marker: str, ref) -> bool:
    """``[n]`` o autor-anio (``(Conneau et al., 2017)`` / ``Conneau et al. (2017)``) frente a los marcadores/autores de la referencia."""
    import re

    if marker in ref.citation_markers:
        return True
    m = re.search(r"([A-Z][A-Za-z\-]+)(?: et al\.)?,? \(?(\d{4})", marker)
    if not m or not ref.parsed_authors or ref.parsed_year is None:
        return False
    first = ref.parsed_authors[0]
    sn = (first.split(",")[0] if "," in first else first.split()[-1]).strip().lower()
    return sn == m.group(1).lower() and str(ref.parsed_year) == m.group(2)


def _match(err: dict[str, Any], verdict, state) -> list[str]:
    """Devuelve los identificadores de las predicciones criticas que corresponden al error sembrado ``err``."""
    kind, d = err["kind"], err["detail"]
    hits: list[str] = []
    if kind == "numeric_mismatch":
        for c in verdict.contradictions:
            if c.severity in ("high", "critical") and c.scope == "internal_inconsistency":
                blob = _seg_text(state, c.side_a_ref) + " " + _seg_text(state, c.side_b_ref) + " " + c.description
                if err["perturbed"] in blob or err["original"] in blob:
                    hits.append(c.contradiction_id)
    elif kind == "retracted_citation":
        for a in verdict.bibliography_audit:
            raw = state.references[a.ref_id].raw_citation_text if a.ref_id in state.references else ""
            if a.integrity_status == "retracted" and d["doi"].lower() in raw.lower():
                hits.append(a.citation_audit_id)
    elif kind == "inverted_attribution":
        marker = d["marker"]
        for a in verdict.bibliography_audit:
            ref = state.references.get(a.ref_id)
            if ref and _marker_matches(marker, ref) and a.attribution_fidelity == "misrepresented_contradicts":
                hits.append(a.citation_audit_id)
    return hits


def evaluate_golden(manifest: dict[str, Any], verdict, state) -> GoldenReport:
    from culsans_research.math_core.epistemics import Mass  # noqa: F401  (documenta la dependencia del calculo de ECE)

    errors = manifest["errors"]
    detections = {e["id"]: bool(_match(e, verdict, state)) for e in errors}
    matched: set[str] = {h for e in errors for h in _match(e, verdict, state)}

    # predicciones criticas: contradicciones high/critical (no de bibliografia), citas retractadas y citas tergiversadas
    preds: list[str] = [c.contradiction_id for c in verdict.contradictions
                        if c.severity in ("high", "critical") and c.scope != "external_conflict"]
    preds += [a.citation_audit_id for a in verdict.bibliography_audit
              if a.integrity_status == "retracted" or a.attribution_fidelity == "misrepresented_contradicts"]
    # un fantasma genuino de bibliografia tambien es una prediccion critica
    preds += [c.contradiction_id for c in verdict.contradictions if c.severity == "critical" and c.scope == "external_conflict"]
    tp = sum(p in matched for p in preds)
    precision = tp / len(preds) if preds else 1.0
    recall = sum(detections.values()) / len(errors) if errors else 1.0

    gray = set(manifest.get("gray_refs", []))
    gray_audits = [a for a in verdict.bibliography_audit
                   if a.ref_id in state.references and any(m in state.references[a.ref_id].citation_markers for m in gray)]
    fp = sum(a.resolution_status == "unresolved_ghost" for a in gray_audits)
    gray_rate = fp / len(gray_audits) if gray_audits else 0.0

    # ECE sobre afirmaciones con estado determinante (supported/contradicted); las abstenciones no se calibran
    seeded_segments = {s.segment_id for s in state.segments.values()
                       if any(e["perturbed"] and e["perturbed"][:60] in s.text for e in errors)}
    probs, outcomes = [], []
    for c in state.claims.values():
        if c.verification_status not in ("supported", "contradicted"):
            continue
        wrong = bool(set(c.supporting_segment_ids) & seeded_segments)
        t = list(c.evidence_ledger_by_source.values())
        if not t:
            continue
        from culsans_research.agents.ledger import ledger_mass

        m, _, _ = ledger_mass(c.evidence_ledger_by_source)
        predicted = c.verification_status
        conf = m.s + m.omega / 2 if predicted == "supported" else m.c + m.omega / 2
        probs.append(min(1.0, conf))
        outcomes.append((predicted == "supported") == (not wrong))
    return GoldenReport(precision=precision, recall=recall, gray_false_ghost_rate=gray_rate,
                        ece=expected_calibration_error(probs, outcomes), n_predictions=len(preds), n_seeded=len(errors),
                        n_detected=sum(detections.values()), n_gray=len(gray_audits), n_ece=len(probs), detections=detections)
