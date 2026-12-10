"""Metricas de cobertura y reglas deterministas del Critico (v3.1 A4). Funciones puras, sin LLM.

Las reglas actuan sobre la etiqueta PROPUESTA por el LLM. Precedencia: 2 > 1 > 3/4.
  Regla 1 (guardia de baja cobertura): critical_claim_coverage < 0.50 y sin contradicciones internas severas, citas
          retractadas ni citas fantasma academicas confirmadas => "inconclusive" y overall_confidence <= 0.35.
  Regla 2 (defecto critico): afirmacion critica contradicha, cita retractada usada como soporte, cita
          misrepresented_contradicts/unresolved_ghost (NO literatura gris) ligada a afirmacion >= 0.65, o contradiccion
          interna high/critical => "major_contradictions_or_gaps".
  Regla 3: "solid_and_consistent" solo con critical_claim_coverage >= 0.80, 100% de criticas "supported", 0
          contradicciones high/critical y bibliography_verification_sufficient; si no, "promising_with_caveats".
  Regla 4: critical_claim_coverage >= 0.50 sin disparar 2 ni 3 => "promising_with_caveats".
"""

from __future__ import annotations

from dataclasses import dataclass, field

from culsans_research.domain.enums import CITATION_AUDIT_THRESHOLD, CRITICAL_CLAIM_THRESHOLD
from culsans_research.domain.state import ResearchRunState

COVERED = ("supported", "partially_supported", "contradicted")
EXTERNAL_ARMS = ("academic_corpus", "cited_work_fulltext")
INTERNAL_KINDS = ("internal_consistency", "data_check")
RESOLVED = ("resolved_exact", "resolved_fuzzy", "unindexed_gray_literature")
LOW_COVERAGE, MID_COVERAGE, HIGH_COVERAGE = 0.50, 0.50, 0.80
LOW_COVERAGE_CONFIDENCE_CAP = 0.35
MIN_RESOLVED_FRACTION, MIN_FIDELITY_CHECKED = 0.70, 0.50
STARVATION_COST_USD = 0.25


@dataclass
class VerdictMetrics:
    claim_verification_coverage: float = 0.0
    critical_claim_coverage: float = 0.0
    external_contrast_ratio: float = 0.0
    audit_complete: bool = False
    bibliography_verification_sufficient: bool = False
    n_critical: int = 0
    all_critical_supported: bool = False


@dataclass
class RuleInputs:
    critical_claim_coverage: float
    all_critical_supported: bool
    critical_contradicted: bool = False
    retracted_as_support: bool = False
    bad_citation_linked: bool = False  # misrepresented_contradicts / unresolved_ghost (no gris) ligada a afirmacion >= 0.65
    internal_severe: bool = False  # contradiccion interna high/critical
    any_severe_contradiction: bool = False  # cualquier contradiccion high/critical (regla 3)
    retracted_any: bool = False
    academic_ghost: bool = False
    bibliography_verification_sufficient: bool = False


@dataclass
class RuleResult:
    label: str
    confidence: float
    fired: list[str] = field(default_factory=list)


def apply_critic_rules(label: str, overall_confidence: float, r: RuleInputs) -> RuleResult:
    fired: list[str] = []
    rule2 = (r.critical_contradicted or r.retracted_as_support or r.bad_citation_linked or r.internal_severe
             or r.academic_ghost)
    rule1 = r.critical_claim_coverage < LOW_COVERAGE  # incondicional: rule2 ya tomo los defectos criticos
    if rule2:
        return RuleResult("major_contradictions_or_gaps", overall_confidence, ["regla 2 (defecto critico)"])
    if rule1:
        return RuleResult("inconclusive", min(overall_confidence, LOW_COVERAGE_CONFIDENCE_CAP),
                          ["regla 1 (baja cobertura de afirmaciones criticas)"])
    solid_ok = (r.critical_claim_coverage >= HIGH_COVERAGE and r.all_critical_supported
                and not r.any_severe_contradiction and r.bibliography_verification_sufficient)
    if label == "solid_and_consistent" and not solid_ok:
        label = "promising_with_caveats"
        fired.append("regla 3 (solid exige cobertura>=0.80, criticas supported, 0 high/critical y bibliografia suficiente)")
    elif label != "solid_and_consistent" and r.critical_claim_coverage >= MID_COVERAGE:
        if label != "promising_with_caveats":
            fired.append("regla 4 (cobertura>=0.50 sin defecto critico)")
        label = "promising_with_caveats"
    return RuleResult(label, overall_confidence, fired)


def _links(state: ResearchRunState) -> dict[str, list[str]]:
    return state.metadata.get("claim_refs", {})


def compute_metrics(state: ResearchRunState, degraded: bool = False, starved: bool = False) -> VerdictMetrics:
    claims = list(state.claims.values())
    crit = [c for c in claims if c.criticality >= CRITICAL_CLAIM_THRESHOLD]

    def covered(cs) -> float:
        return sum(c.verification_status in COVERED for c in cs) / len(cs) if cs else 0.0

    m = VerdictMetrics()
    m.claim_verification_coverage = covered(claims)
    m.n_critical = len(crit)
    # sin afirmaciones criticas la cobertura critica degenera a la cobertura general (no es vacuamente 1.0)
    m.critical_claim_coverage = covered(crit) if crit else m.claim_verification_coverage
    pool = crit or claims
    m.all_critical_supported = bool(pool) and all(c.verification_status == "supported" for c in pool)

    questions: dict[str, list] = {}
    for q in state.subquestions.values():
        for cid in q.target_claim_ids:
            questions.setdefault(cid, []).append(q)
    ev_by_q: dict[str, list] = {}
    for e in state.evidence.values():
        ev_by_q.setdefault(e.question_id, []).append(e)

    def external_hit(cid: str, arms: tuple[str, ...] | None = None) -> bool:
        return any(e.origin_scope == "external_source" and (arms is None or e.source_id in arms)
                   for q in questions.get(cid, []) for e in ev_by_q.get(q.question_id, []))

    m.external_contrast_ratio = (sum(external_hit(c.claim_id) and c.evaluated_with_evidence_steps > 0 for c in claims)
                                / len(claims)) if claims else 0.0

    crit_eval = (sum(c.evaluated_with_evidence_steps >= 1 for c in crit) / len(crit)) if crit else 1.0
    non_internal = [c for c in claims if not (questions.get(c.claim_id) and all(q.inquiry_kind in INTERNAL_KINDS for q in questions[c.claim_id]))]
    ext_ok = all(external_hit(c.claim_id, EXTERNAL_ARMS) for c in non_internal)
    m.audit_complete = bool(claims) and crit_eval >= 0.80 and ext_ok and not degraded and not starved

    audits = list(state.citation_audits.values())
    if state.references and audits:
        resolved = sum(a.resolution_status in RESOLVED for a in audits) / len(audits)
        linked = [a for a in audits if any(state.claims[c].criticality >= CITATION_AUDIT_THRESHOLD
                                           for c in a.linked_claim_ids if c in state.claims)]
        checked = (sum(a.attribution_fidelity != "not_checked" for a in linked) / len(linked)) if linked else 1.0
        m.bibliography_verification_sufficient = resolved >= MIN_RESOLVED_FRACTION and checked >= MIN_FIDELITY_CHECKED
    return m


def rule_inputs(state: ResearchRunState, m: VerdictMetrics) -> RuleInputs:
    claims = state.claims
    audits = list(state.citation_audits.values())

    def linked_to(a, thr):  # afirmaciones ligadas con criticidad >= thr
        return [c for c in a.linked_claim_ids if c in claims and claims[c].criticality >= thr]

    contras = list(state.contradictions.values())
    severe = [c for c in contras if c.severity in ("high", "critical")]
    return RuleInputs(
        critical_claim_coverage=m.critical_claim_coverage, all_critical_supported=m.all_critical_supported,
        critical_contradicted=any(c.criticality >= CRITICAL_CLAIM_THRESHOLD and c.verification_status == "contradicted"
                                  for c in claims.values()),
        retracted_as_support=any(
            a.integrity_status == "retracted" and (a.linked_claim_ids or (
                a.ref_id in state.references and state.references[a.ref_id].in_text_mention_segment_ids)) for a in audits),
        bad_citation_linked=any(
            a.resolution_status == "unresolved_ghost" or a.attribution_fidelity == "misrepresented_contradicts"
            for a in audits if linked_to(a, CITATION_AUDIT_THRESHOLD)),
        internal_severe=any(c.scope in ("internal_inconsistency", "method_vs_claim") and c.severity in ("high", "critical")
                            for c in contras),
        any_severe_contradiction=bool(severe),
        retracted_any=any(a.integrity_status == "retracted" for a in audits),
        academic_ghost=any(a.resolution_status == "unresolved_ghost" for a in audits),
        bibliography_verification_sufficient=m.bibliography_verification_sufficient,
    )
