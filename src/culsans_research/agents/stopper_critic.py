"""Agente 4: criterios de parada (deterministas), auditoria critica y dictamen."""

from __future__ import annotations

import json

from culsans_research.agents.critic_rules import (
    STARVATION_COST_USD,
    apply_critic_rules,
    compute_metrics,
    rule_inputs,
)
from culsans_research.agents.llm_utils import call_validated
from culsans_research.domain.enums import CRITICAL_CLAIM_THRESHOLD
from culsans_research.domain.llm_outputs import ScientificVerdictDraft
from culsans_research.domain.schemas import ClaimEvaluationItem, ScientificVerdict
from culsans_research.domain.state import ResearchRunState
from culsans_research.math_core.stopping import ClaimSnapshot, StopDecision, evaluate_stop
from culsans_research.ports.llm import StructuredLLMPort
from culsans_research.prompts.loader import load_prompt
from culsans_research.tracing import TraceRecorder


class StopperCriticAgent:
    def __init__(
        self, tracer: TraceRecorder, llm: StructuredLLMPort, epsilon: float = 0.12, k: int = 3,
        crit_threshold: float = CRITICAL_CLAIM_THRESHOLD, conf_threshold: float = 0.60,
    ) -> None:
        self.tracer, self.llm = tracer, llm
        self.epsilon, self.k, self.crit_t, self.conf_t = epsilon, k, crit_threshold, conf_threshold

    @staticmethod
    def output_language_label(state: ResearchRunState) -> str:
        lang = state.metadata.get("output_language", "es")
        if lang == "same":  # mismo idioma que el documento auditado
            lang = state.profile.detected_language if state.profile else "es"
        return {"es": "español", "en": "English"}.get(lang, lang)

    # ---------------------------------------------------------------- parada
    def _snapshots(self, state: ResearchRunState) -> list[ClaimSnapshot]:
        documented = {c.claim_id for c in state.contradictions.values() if c.claim_id}
        return [
            ClaimSnapshot(c.criticality, c.verification_status, c.current_confidence, c.claim_id in documented)
            for c in state.claims.values()
        ]

    def critical_pass_complete(self, state: ResearchRunState) -> bool:
        """Toda afirmacion critica (>=0.75) fue evaluada con evidencia al menos una vez."""
        return all(c.evaluated_with_evidence_steps >= 1 for c in state.claims.values() if c.criticality >= self.crit_t)

    @staticmethod
    def _fresh_claims_left(state: ResearchRunState) -> bool:
        """Con ``coverage_first``: hay afirmaciones sin NINGUNA evaluacion y con una subpregunta sin intentos. El novelty decay
        no puede parar la corrida mientras queden (la corrida real dejo 8 de 20 afirmaciones sin evaluar)."""
        if not state.metadata.get("coverage_first"):
            return False
        fresh = {c for q in state.subquestions.values() if q.status == "pending" and q.attempts == 0 for c in q.target_claim_ids}
        return any(c in state.claims and state.claims[c].evaluated_with_evidence_steps == 0 for c in fresh)

    def decide(self, state: ResearchRunState) -> StopDecision:
        with self.tracer.span("stopper_critic", "evaluate_stop", "decide_stop", step=state.step,
                              caused_by=state.last_stage_event_id) as sp:
            d = evaluate_stop(
                step=state.step, max_steps=state.budget.max_steps, tokens_used=state.tokens_used,
                max_tokens=state.budget.max_tokens, elapsed_sec=state.elapsed_sec, max_time_sec=state.budget.max_time_sec,
                claims=self._snapshots(state), round_novelty=state.round_novelty, epsilon=self.epsilon, k=self.k,
                crit_threshold=self.crit_t, conf_threshold=self.conf_t,
                critical_pass_complete=self.critical_pass_complete(state) and not self._fresh_claims_left(state),
                cost_usd=state.cost_usd, max_cost_usd=state.budget.max_cost_usd, closing_reserve=state.budget.closing_reserve,
            )
            sp.metric("stop", float(d.stop))
            sp.summarize(f"{'PARAR' if d.stop else 'continuar'}: {d.reason} {d.detail}".strip())
        state.last_stage_event_id = self.tracer.last_event_id
        return d

    # ---------------------------------------------------------------- critica
    def critic_notes(self, state: ResearchRunState, stop: StopDecision) -> list[str]:
        notes: list[str] = []
        if state.metadata.get("external_unavailable"):
            notes.append("Corpus externo NO disponible (OpenAlex/Semantic Scholar/Crossref): la auditoria se degrado a modo interno; "
                         "no se simulo ningun contraste y la etiqueta no puede superar 'inconclusive'.")
        if state.metadata.get("internal_only"):
            notes.append("Modo --internal-only: no se contrasto con literatura externa; la etiqueta no puede superar 'inconclusive'.")
        for w in (state.metadata.get("load_report") or {}).get("warnings", []):
            notes.append(f"Informe de carga: {w}")
        if str(state.metadata.get("embedder", "")).startswith("hash"):
            notes.append("Embeddings DEGRADADOS (HashEmbedder): relevancia y novedad menos fiables; instale el extra 'embeddings' (BAAI/bge-m3).")
        if stop.reason == "premature_starvation":
            notes.append(f"Auditoria inconclusa por inanicion prematura ({stop.detail}): suba --max-steps; audit_complete=False.")
        if stop.reason == "hard_budget":
            notes.append(f"Parada por presupuesto duro ({stop.detail}): la cobertura puede ser incompleta.")
        if stop.reason == "novelty_decay":
            notes.append("Parada por decaimiento de novedad: es posible que existan fuentes no exploradas.")
        if state.profile and state.profile.structure_confidence < 0.6:
            notes.append(f"structure_confidence={state.profile.structure_confidence:.2f} < 0.6: inconsistencias de formato degradadas a aviso.")
        audits = list(state.citation_audits.values())
        for level, label in (("metadata_only", "solo metadatos"), ("abstract_only", "solo abstract")):
            ids = [a.ref_id for a in audits if a.content_access_level == level]
            if ids:  # UNA nota agrupada (no una linea por referencia)
                notes.append(f"{len(ids)} referencias con {label} ({level}); fidelidad de atribucion no comprobable: {', '.join(ids[:8])}"
                             + (" ..." if len(ids) > 8 else ""))
        failed = [a.ref_id for a in audits if a.resolution_status == "lookup_failed"]
        if failed:
            notes.append(f"{len(failed)} referencias no se pudieron verificar por fallo de red (lookup_failed; NO son citas fantasma): "
                         f"{', '.join(failed[:8])}. Repita la auditoria para reintentarlas.")
        unverified = [a.ref_id for a in audits if a.resolution_status == "unverified_gray_source"]
        if unverified:
            notes.append(f"{len(unverified)} fuentes grises sin verificar (URL sin respuesta y sin archivo): se informan, no son fantasmas.")
        gray = [a.ref_id for a in audits if a.resolution_status == "unindexed_gray_literature"]
        if gray:
            notes.append(f"{len(gray)} referencias de literatura gris no indexada con URL comprobada (severidad baja).")
        for c in state.claims.values():
            if c.criticality >= self.crit_t and c.verification_status == "unverified":
                notes.append(f"Afirmacion critica {c.claim_id} sin verificar.")
        # Sesgo de confirmacion: critica soportada solo por una fuente y sin evidencia en contra
        for c in state.claims.values():
            if c.criticality >= self.crit_t and c.verification_status == "supported":
                evs = {e for a in state.assessments.values() if c.claim_id in a.claim_ids
                       for e in a.supporting_evidence_ids + a.contradicting_evidence_ids}
                sources = {state.evidence[e].source_id for e in evs if e in state.evidence}
                if len(sources) <= 1:
                    notes.append(f"Posible sesgo de confirmacion: {c.claim_id} respaldada por una sola fuente.")
        return notes

    # ---------------------------------------------------------------- dictamen
    async def compile_verdict(self, state: ResearchRunState, stop: StopDecision) -> ScientificVerdict:
        assert state.document is not None and state.profile is not None
        prompt = load_prompt("verdict_synthesizer")
        last = self._last_assessments(state)
        claims_json = [
            {"claim_id": c.claim_id, "statement": c.statement, "criticality": c.criticality,
             "status": "no_evaluada" if c.verification_status == "unverified" else c.verification_status,
             "confidence": round(c.current_confidence, 4),
             "belief_mass": last[c.claim_id].belief_mass if c.claim_id in last else None,
             "entropy_bits": last[c.claim_id].entropy_score if c.claim_id in last else None,
             "supporting_segment_ids": c.supporting_segment_ids,
             "supporting_evidence_ids": last[c.claim_id].supporting_evidence_ids if c.claim_id in last else [],
             "contradiction_ids": last[c.claim_id].contradiction_ids if c.claim_id in last else []}
            for c in state.claims.values()
        ]
        bib = self._bibliography_metrics(state)
        ctx = dict(
            profile_json=state.profile.model_dump_json(exclude={"sections_map"}),
            bibliography_audit_summary_json=json.dumps(self.bibliography_summary(state, bib), ensure_ascii=False),
            claims_and_assessments_json=json.dumps(claims_json, ensure_ascii=False),
            contradictions_json=json.dumps([c.model_dump(mode="json") for c in state.contradictions.values()], ensure_ascii=False),
            stopping_context_json=json.dumps({"reason": stop.reason, "detail": stop.detail, "step": state.step, "tokens_used": state.tokens_used}),
            output_language=self.output_language_label(state),
        )
        system, user = prompt.render(**ctx)

        def validate(d: ScientificVerdictDraft) -> None:
            known = state.known_ids()
            for ce in d.claim_evaluations:
                if ce.claim_id not in state.claims:
                    raise ValueError(f"claim_id inexistente: {ce.claim_id}")
                for ref in ce.supporting_segment_ids + ce.supporting_evidence_ids + ce.contradiction_ids:
                    if ref not in known:
                        raise ValueError(f"id huerfano en la evaluacion de {ce.claim_id}: {ref}")

        with self.tracer.span("stopper_critic", "compile_verdict", "synthesize", step=state.step,
                              caused_by=state.last_stage_event_id, inputs=list(state.claims)) as sp:
            res = await call_validated(self.llm, task="verdict_synthesizer_critic_v1", system=system, user=user,
                                       response_model=ScientificVerdictDraft, validator=validate)
            draft: ScientificVerdictDraft = res.value  # type: ignore[assignment]
            state.charge(res)
            degraded = bool(state.metadata.get("internal_only") or state.metadata.get("external_unavailable"))
            stop = self._starvation(state, stop)
            metrics = compute_metrics(state, degraded=degraded, starved=stop.reason == "premature_starvation")
            res_rules = apply_critic_rules(draft.overall_verdict_label, self._overall_confidence(state), rule_inputs(state, metrics))
            label = res_rules.label
            if degraded and label in ("solid_and_consistent", "promising_with_caveats"):
                label = "inconclusive"  # sin contraste externo: nunca se afirma haber contrastado
            cap = state.metadata.get("label_cap")
            if cap == "promising_with_caveats" and label == "solid_and_consistent":
                label = "promising_with_caveats"  # estructura dudosa tras el segundo lector
            notes = list(draft.critic_notes) + [n for n in self.critic_notes(state, stop) if n not in draft.critic_notes]
            if label != draft.overall_verdict_label:
                why = "; ".join(res_rules.fired) or ("sin contraste externo" if degraded else "limite de estructura")
                notes.append(f"Etiqueta ajustada por reglas deterministas: {draft.overall_verdict_label} -> {label} ({why}).")
                sp.warn()
            notes = list(dict.fromkeys(n.strip() for n in notes if n and n.strip()))  # sin notas repetidas
            confidence = res_rules.confidence
            ri = rule_inputs(state, metrics)
            review_required = bool(
                ri.academic_ghost or ri.retracted_as_support or label == "major_contradictions_or_gaps"
                or any(c.severity == "critical" for c in state.contradictions.values()))
            evals = [self._evaluation_item(state, ce, sp.event_id) for ce in draft.claim_evaluations]
            verdict = ScientificVerdict(
                run_id=state.run_id, document_id=state.document.document_id, overall_verdict_label=label,
                overall_confidence=confidence, executive_judgment=draft.executive_judgment,
                methodological_assessment=draft.methodological_assessment, claim_evaluations=evals,
                contradictions=list(state.contradictions.values()), open_questions_and_gaps=draft.open_questions_and_gaps,
                stopping_decision={"reason": stop.reason, "detail": stop.detail},
                critic_notes=notes,
                audit_trail_summary={
                    "steps": state.step, "tokens_used": state.tokens_used, "n_trace_events": len(self.tracer.events) + 1,
                    "n_claims": len(state.claims), "n_evidence": len(state.evidence), "prompt_sha256": prompt.sha256,
                    "load_report": state.metadata.get("load_report"),
                    "cost_usd": round(state.cost_usd, 4), "max_cost_usd": state.budget.max_cost_usd,
                },
                bibliography_audit=list(state.citation_audits.values()), bibliography_metrics=bib,
                claim_verification_coverage=metrics.claim_verification_coverage,
                critical_claim_coverage=metrics.critical_claim_coverage,
                external_contrast_ratio=metrics.external_contrast_ratio, audit_complete=metrics.audit_complete,
                bibliography_verification_sufficient=metrics.bibliography_verification_sufficient,
                human_review_required=review_required, stopping_reason=stop.reason,
                created_by_event_id=sp.event_id,
            )
            sp.payload = {"prompt": prompt.sha256}
            sp.set_outputs(verdict.verdict_id)
            sp.summarize(f"Dictamen: {label} (confianza {verdict.overall_confidence:.2f})")
        state.last_stage_event_id = self.tracer.last_event_id
        return verdict

    @staticmethod
    def _evaluation_item(state: ResearchRunState, ce, event_id: str) -> ClaimEvaluationItem:
        """Estado y confianza salen del motor D-S (codigo); del LLM solo se toma la redaccion y las referencias."""
        claim = state.claims[ce.claim_id]
        data = ce.model_dump()
        data.update(status=claim.verification_status, confidence=claim.current_confidence)  # 'unverified' = nunca evaluada
        return ClaimEvaluationItem(**data, created_by_event_id=event_id)

    @staticmethod
    def _last_assessments(state: ResearchRunState):
        out = {}
        for a in state.assessments.values():  # insertion order = cronologico
            for cid in a.claim_ids:
                out[cid] = a
        return out

    @staticmethod
    def bibliography_summary(state: ResearchRunState, bib: dict[str, int], top: int = 5) -> dict:
        """Resumen compacto para el dictamen: n.o de referencias, estados de existencia y de fidelidad, y las 5 mas relevantes
        (ligadas a las afirmaciones de mayor criticidad). Evita que el LLM afirme que 'faltan referencias'."""
        from collections import Counter

        audits = list(state.citation_audits.values())
        crit = {c.claim_id: c.criticality for c in state.claims.values()}

        def weight(a):
            return max([crit.get(c, 0.0) for c in a.linked_claim_ids] or [0.0])

        best = sorted(audits, key=lambda a: (-weight(a), a.ref_id))[:top]
        return {
            "references_extracted": len(state.references),
            "nota": "La lista de referencias SI fue extraida y auditada (se omite de los segmentos por diseno): "
                    "NO afirmes que faltan referencias.",
            "por_estado_de_existencia": dict(Counter(a.resolution_status for a in audits)),
            "grises": bib.get("unindexed_gray_literature_count", 0) + bib.get("unverified_gray_source_count", 0),
            "fantasmas": bib.get("ghost_citations_count", 0), "lookup_failed": bib.get("lookup_failed_count", 0),
            "fidelidad_comprobada_por_estado": dict(Counter(a.attribution_fidelity for a in audits if a.attribution_fidelity != "not_checked")),
            "fidelidad_no_comprobada": sum(a.attribution_fidelity == "not_checked" for a in audits),
            "metricas": bib,
            "referencias_mas_relevantes": [
                {"ref_id": a.ref_id, "estado": a.resolution_status, "fidelidad": a.attribution_fidelity,
                 "texto": (state.references[a.ref_id].raw_citation_text[:90] if a.ref_id in state.references else "")}
                for a in best],
        }

    @staticmethod
    def _bibliography_metrics(state: ResearchRunState) -> dict[str, int]:
        audits = list(state.citation_audits.values())
        return {
            "ghost_citations_count": sum(a.resolution_status == "unresolved_ghost" for a in audits),
            "retracted_citations_count": sum(a.integrity_status == "retracted" for a in audits),
            "misrepresented_citations_count": sum(a.attribution_fidelity == "misrepresented_contradicts" for a in audits),
            "unindexed_gray_literature_count": sum(a.resolution_status == "unindexed_gray_literature" for a in audits),
            "unverified_gray_source_count": sum(a.resolution_status == "unverified_gray_source" for a in audits),
            "lookup_failed_count": sum(a.resolution_status == "lookup_failed" for a in audits),
        }

    def _overall_confidence(self, state: ResearchRunState) -> float:
        """Media de ``current_confidence`` (= 1 - m(Omega), solo D-S) ponderada por criticidad sobre TODAS las
        afirmaciones: una afirmacion sin evaluar aporta 0.0 (ignorancia pura), no se ignora."""
        tw = sum(c.criticality for c in state.claims.values())
        return sum(c.criticality * c.current_confidence for c in state.claims.values()) / tw if tw else 0.0

    def _starvation(self, state: ResearchRunState, stop: StopDecision) -> StopDecision:
        """B5.3: parada por presupuesto con gasto < $0.25 y criticas sin cobertura => premature_starvation."""
        if stop.reason != "hard_budget" or state.cost_usd >= STARVATION_COST_USD:
            return stop
        pending = [c for c in state.claims.values() if c.criticality >= self.crit_t and c.evaluated_with_evidence_steps == 0]
        if not pending:
            return stop
        return StopDecision(True, "premature_starvation",
                            f"{stop.detail}; gasto ${state.cost_usd:.3f} < ${STARVATION_COST_USD:.2f} con {len(pending)} criticas sin evaluar")
