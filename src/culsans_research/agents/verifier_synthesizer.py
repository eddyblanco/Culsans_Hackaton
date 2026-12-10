"""Agente 3: NLI con alineacion de alcance (LLM) + Bayes / Dempster-Shafer / entropia (determinista)."""

from __future__ import annotations

import asyncio
import re

from culsans_research.agents.ledger import (
    DocMass,
    collapse_by_document,
    internal_discount_for,
    ledger_mass,
    merge_into_ledger,
)
from culsans_research.agents.llm_utils import call_validated
from culsans_research.domain.llm_outputs import CitationFidelityLLMOutput, ClaimVerificationLLMOutput
from culsans_research.domain.schemas import (
    ContradictionRecord,
    EvidenceItem,
    SubQuestion,
    VerificationAssessment,
)
from culsans_research.domain.state import ResearchRunState
from culsans_research.math_core.epistemics import (
    Mass,
    discounted_mass,
    shannon_entropy,
    stance_distribution,
    status_from_mass,
)
from culsans_research.ports.llm import StructuredLLMPort
from culsans_research.prompts.loader import load_prompt
from culsans_research.tracing import TraceRecorder

SEVERITY_ORDER = ["low", "medium", "high", "critical"]


MAX_EVIDENCE_PER_CALL = 5
MAX_CITATIONS_PER_STEP = 3  # referencias pendientes procesadas en lote por paso de citation_verification  # cada llamada al verificador recibe como maximo 5 EvidenceItem


def _quality(ev: EvidenceItem) -> int:
    return 0 if ev.access_level in ("abstract_only", "metadata_only") else 1


SCOPE_WEIGHT = {"full": 1.0, "partial": 0.5, "mismatch": 0.0}


def _norm_text(t: str) -> str:
    return " ".join(re.sub(r"[^\w%.]+", " ", t.lower()).split())


def _quote_in_passages(quote: str, evidences: list) -> bool:
    """La frase que el LLM dice textual debe estar (normalizada) en algun pasaje recuperado; minimo 25 caracteres."""
    q = _norm_text(quote or "")
    return len(q) >= 25 and any(q in _norm_text(e.content) for e in evidences)


class VerifierSynthesizerAgent:
    def __init__(self, tracer: TraceRecorder, llm: StructuredLLMPort) -> None:
        self.tracer, self.llm = tracer, llm

    @staticmethod
    def _discount(state: ResearchRunState, claim_id: str) -> float:
        kinds = {q.inquiry_kind for q in state.subquestions.values() if claim_id in q.target_claim_ids}
        return internal_discount_for(kinds)

    # ------------------------------------------------------------------ NLI
    async def verify(
        self, state: ResearchRunState, q: SubQuestion, evidences: list[EvidenceItem]
    ) -> list[VerificationAssessment]:
        if q.inquiry_kind == "citation_verification":
            return await self._verify_citations(state, q, evidences)
        prompt = load_prompt("scientific_verifier")
        assessments: list[VerificationAssessment] = []
        with self.tracer.span("verifier_synthesizer", "read_evidence_context", "read", step=state.step,
                              caused_by=state.last_stage_event_id,
                              inputs=[q.question_id, *q.target_claim_ids, *[e.evidence_id for e in evidences]]) as sp0:
            sp0.summarize(f"Contexto: {len(evidences)} evidencias, {len(q.target_claim_ids)} afirmaciones")
        mean_nov = sum(e.novelty_score for e in evidences) / len(evidences) if evidences else 0.0
        for cid in q.target_claim_ids:
            claim = state.claims[cid]
            if not evidences:
                assessments.append(self._empty(state, q, cid))
                continue
            all_j, all_d = [], []
            batches = [evidences[i:i + MAX_EVIDENCE_PER_CALL] for i in range(0, len(evidences), MAX_EVIDENCE_PER_CALL)]

            def make_validator(ev_ids, cid=cid):
                def validate(out: ClaimVerificationLLMOutput) -> None:
                    if out.claim_id != cid:
                        raise ValueError(f"claim_id {out.claim_id} != {cid}")
                    got = [j.evidence_id for j in out.judgements]
                    if any(i not in ev_ids for i in got):
                        raise ValueError(f"evidence_id inexistentes: {[i for i in got if i not in ev_ids]}")
                    known = state.known_ids()
                    for d in out.detected_contradictions:
                        bad = [r for r in (d.evidence_id, d.side_a_ref, d.side_b_ref) if r not in known]
                        if bad:
                            raise ValueError(f"ids inexistentes en detected_contradictions: {bad}")
                return validate

            # Los lotes son independientes: las llamadas al LLM van en paralelo; el estado y la traza se aplican en orden
            rendered = [prompt.render(claim=claim, subquestion=q, evidence_items=batch) for batch in batches]
            results = await asyncio.gather(*[
                call_validated(self.llm, task="scientific_verifier_v1", system=sy, user=us,
                               response_model=ClaimVerificationLLMOutput,
                               validator=make_validator({e.evidence_id for e in batch}))
                for batch, (sy, us) in zip(batches, rendered, strict=True)])
            for res in results:
                with self.tracer.span("verifier_synthesizer", "nli_evaluate", "verify", step=state.step) as sp1:
                    part: ClaimVerificationLLMOutput = res.value  # type: ignore[assignment]
                    state.charge(res)
                    sp1.payload = {"prompt": prompt.sha256}
                    sp1.metric("tokens", res.tokens)
                    sp1.metric("latency_ms", res.latency_ms)
                    sp1.summarize(f"NLI + alineacion de alcance sobre {len(part.judgements)} evidencias")
                all_j += part.judgements
                all_d += part.detected_contradictions
            out = ClaimVerificationLLMOutput(claim_id=cid, judgements=all_j, detected_contradictions=all_d,
                                             aggregate_status=part.aggregate_status)
            assessments.append(self._fuse(state, q, claim.claim_id, evidences, out, mean_nov))
        # actualiza la subpregunta
        if assessments:
            omegas = [a.belief_mass["uncertain"] for a in assessments if a.belief_mass]
            q.confidence = 1.0 - (sum(omegas) / len(omegas) if omegas else 1.0)
        q.novelty_history.append(mean_nov)
        q.status = "resolved" if q.confidence >= 0.7 else ("exhausted" if q.attempts >= q.max_attempts else "pending")
        state.last_stage_event_id = self.tracer.last_event_id
        return assessments

    def _empty(self, state: ResearchRunState, q: SubQuestion, cid: str) -> VerificationAssessment:
        with self.tracer.span("verifier_synthesizer", "no_evidence", "synthesize", step=state.step) as sp:
            claim = state.claims[cid]
            a = VerificationAssessment(
                run_id=state.run_id, step=state.step, question_id=q.question_id, claim_ids=[cid],
                verdict_status="insufficient_evidence", conclusion_summary="No se recupero evidencia nueva.",
                prior_confidence=claim.current_confidence, posterior_confidence=claim.current_confidence,
                belief_mass=Mass.vacuous().as_belief_dict(), entropy_score=0.0, created_by_event_id=sp.event_id,
            )
            state.assessments[a.assessment_id] = a
            sp.set_outputs(a.assessment_id)
            sp.warn()
            sp.summarize("Sin evidencia: masa vacua, la afirmacion no cambia")
        return a

    def _fuse(
        self, state: ResearchRunState, q: SubQuestion, cid: str, evidences: list[EvidenceItem],
        out: ClaimVerificationLLMOutput, mean_nov: float,
    ) -> VerificationAssessment:
        claim = state.claims[cid]
        by_id = {e.evidence_id: e for e in evidences}
        with self.tracer.span("verifier_synthesizer", "dempster_shafer_combine", "transform", step=state.step) as sp2:
            items: list[DocMass] = []
            masses: list[Mass] = []
            w_sup = w_part = w_con = w_insuf = 0.0
            supporting, contradicting = [], []
            for j in out.judgements:
                ev = by_id[j.evidence_id]
                p_s, p_c, p_u = j.p_support, j.p_contradict, j.p_uncertain
                # Guardia de alcance sobre el PESO w (afecta por igual a apoyo y contradiccion): mismatch -> evidencia de otro
                # alcance, no cuenta (masa vacua); partial -> mitad de peso. Antes solo se movia p_contradict y el apoyo de
                # alcance distinto contaba completo (asimetria que inflaba "supported").
                w = ev.credibility_score * ev.relevance_score * SCOPE_WEIGHT.get(j.scope_match, 1.0)
                m = discounted_mass(p_s, p_c, p_u, w)
                masses.append(m)
                items.append(DocMass(ev.source_document_key, m, w, w * (p_s + p_c), _quality(ev)))
                if j.scope_match == "full":
                    w_sup += w * p_s
                else:
                    w_part += w * p_s
                w_con += w * p_c
                w_insuf += w * p_u + (1.0 - w)
                (supporting if p_s > p_c else contradicting if p_c > p_s else []).append(ev.evidence_id)
            # Independencia: una masa por documento fuente; acumulacion entre pasos en el libro mayor del claim
            merge_into_ledger(claim.evidence_ledger_by_source,
                              collapse_by_document(items, average_on_clash=q.inquiry_kind == "internal_consistency"))
            mass, k_max, extreme = ledger_mass(claim.evidence_ledger_by_source, self._discount(state, claim.claim_id))
            prior = claim.current_confidence
            posterior = 1.0 - mass.omega  # certeza = 1 - m(Omega); parte de 0.0 (ignorancia pura)
            if out.judgements:
                claim.evaluated_with_evidence_steps += 1
            ent = shannon_entropy(stance_distribution(w_sup, w_part, w_con, w_insuf))
            status = status_from_mass(mass, claim.evaluated_with_evidence_steps > 0, extreme)
            sp2.metric("conflict_k", k_max)
            sp2.metric("entropy_bits", ent)
            sp2.metric("m_omega", mass.omega)
            sp2.summarize(f"D-S: m(S)={mass.s:.2f} m(C)={mass.c:.2f} m(Omega)={mass.omega:.2f}, K={k_max:.2f}, H={ent:.2f} bits "
                          f"({len(claim.evidence_ledger_by_source)} fuentes independientes)")
        with self.tracer.span("verifier_synthesizer", "classify_contradictions", "verify", step=state.step) as sp3:
            ctr_ids = self._contradictions(state, claim.claim_id, out, by_id, extreme, k_max, masses, sp3.event_id, sp3)
            sp3.set_outputs(*ctr_ids)
            sp3.summarize(f"{len(ctr_ids)} contradicciones registradas")
        with self.tracer.span("verifier_synthesizer", "synthesize_assessment", "synthesize", step=state.step) as sp4:
            a = VerificationAssessment(
                run_id=state.run_id, step=state.step, question_id=q.question_id, claim_ids=[cid], verdict_status=status,  # type: ignore[arg-type]
                conclusion_summary=f"{status}: m(S)={mass.s:.2f}, m(C)={mass.c:.2f}, m(Omega)={mass.omega:.2f}",
                supporting_segment_ids=sorted({s for e in supporting for s in by_id[e].supporting_segment_ids}),
                supporting_evidence_ids=supporting, contradicting_evidence_ids=contradicting, contradiction_ids=ctr_ids,
                prior_confidence=prior, posterior_confidence=posterior,
                belief_mass=mass.as_belief_dict(k_max), entropy_score=ent, created_by_event_id=sp4.event_id,
            )
            state.assessments[a.assessment_id] = a
            claim.current_confidence = posterior
            claim.verification_status = status  # type: ignore[assignment]
            sp4.set_inputs(*[e.evidence_id for e in evidences])
            sp4.set_outputs(a.assessment_id)
            sp4.metric("posterior", posterior)
            sp4.summarize(f"Afirmacion {cid}: {status}, confianza {claim.current_confidence:.2f}")
        return a

    def _contradictions(
        self, state, claim_id, out, by_id, extreme, k_max, masses, event_id, span
    ) -> list[str]:
        ids: list[str] = []
        low_structure = state.profile is not None and state.profile.structure_confidence < 0.6
        judgements = {j.evidence_id: j for j in out.judgements}
        for d in out.detected_contradictions:
            j = judgements.get(d.evidence_id)
            if j is None or j.scope_match == "mismatch" or j.p_contradict < 0.5:
                continue  # el LLM declaro contradiccion sin sustento: se descarta (scope alignment)
            sev = d.severity
            if low_structure and d.scope == "internal_inconsistency":
                sev = "low"  # parser dudoso -> degradar a aviso (riesgo 3)
                span.warn()
            rec = ContradictionRecord(
                run_id=state.run_id, claim_id=claim_id, scope=d.scope, severity=sev,
                description=d.exact_discrepancy, side_a_ref=d.side_a_ref, side_b_ref=d.side_b_ref,
                uncertainty_metric=k_max, created_by_event_id=event_id,
            )
            state.contradictions[rec.contradiction_id] = rec
            ids.append(rec.contradiction_id)
        if extreme and not ids:
            ranked = sorted(out.judgements, key=lambda j: j.p_support)
            a, b = ranked[-1].evidence_id, ranked[0].evidence_id
            external = any(by_id[e].origin_scope == "external_source" for e in (a, b))
            rec = ContradictionRecord(
                run_id=state.run_id, claim_id=claim_id, scope="external_conflict" if external else "internal_inconsistency",
                severity="medium", description=f"Conflicto extremo entre evidencias (K={k_max:.2f}); se preserva la incertidumbre",
                side_a_ref=a, side_b_ref=b, uncertainty_metric=k_max, created_by_event_id=event_id,
            )
            state.contradictions[rec.contradiction_id] = rec
            ids.append(rec.contradiction_id)
        return ids

    # ------------------------------------------------------- citation fidelity
    async def _verify_citations(
        self, state: ResearchRunState, q: SubQuestion, evidences: list[EvidenceItem]
    ) -> list[VerificationAssessment]:
        """Fidelidad de cita en LOTE: hasta 3 referencias pendientes (attribution_fidelity == not_checked) por paso, con las
        llamadas al LLM en paralelo; el estado y la traza se aplican despues en orden determinista."""
        prompt = load_prompt("citation_fidelity")
        out_assessments: list[VerificationAssessment] = []
        with self.tracer.span("verifier_synthesizer", "read_evidence_context", "read", step=state.step,
                              caused_by=state.last_stage_event_id, inputs=[q.question_id, *[e.evidence_id for e in evidences]]) as sp0:
            sp0.summarize(f"Pasajes del trabajo citado: {len(evidences)}")
        mean_nov = sum(e.novelty_score for e in evidences) / len(evidences) if evidences else 0.0
        for cid in q.target_claim_ids:
            claim = state.claims[cid]
            ref_ids = state.metadata.get("claim_refs", {}).get(cid, [])
            audits = [a for a in state.citation_audits.values() if a.ref_id in ref_ids]
            if not evidences or not audits:
                out_assessments.append(self._empty(state, q, cid))
                continue
            groups: dict[str, list[EvidenceItem]] = {}
            for e in evidences:
                groups.setdefault(e.source_document_key, []).append(e)
            jobs = [(next(a for a in audits if a.canonical_doi_or_id == k), evs) for k, evs in groups.items()
                    if any(a.canonical_doi_or_id == k for a in audits)]
            # Solo referencias PENDIENTES: re-juzgar una ya comprobada cuesta una llamada y, con otro pasaje, cambia el veredicto
            # (corrida real: la misma referencia salio unrelated_padding, faithful y comparative_reference en 3 pasos).
            jobs = [j for j in jobs if j[0].attribution_fidelity == "not_checked"][:MAX_CITATIONS_PER_STEP]
            if not jobs:
                out_assessments.append(self._empty(state, q, cid))
                continue
            rendered, validators = [], []
            for audit, evs in jobs:
                ref = state.references[audit.ref_id]
                access = state.metadata.get("access_levels", {}).get(audit.ref_id, audit.content_access_level)
                rendered.append(prompt.render(ref=ref, claim=claim, evidence_items=evs, access_level=access))

                def validate(o: CitationFidelityLLMOutput, ev_ids={e.evidence_id for e in evs}, rid=ref.ref_id, cid=cid) -> None:
                    bad = [i for i in o.cited_passage_evidence_ids if i not in ev_ids]
                    if bad:
                        raise ValueError(f"evidence_id inexistentes: {bad}")
                    if o.ref_id != rid or o.claim_id != cid:
                        raise ValueError("ref_id/claim_id no coinciden con la peticion")
                validators.append(validate)
            results = await asyncio.gather(*[
                call_validated(self.llm, task="citation_fidelity_v1", system=sy, user=us,
                               response_model=CitationFidelityLLMOutput, validator=v)
                for (sy, us), v in zip(rendered, validators, strict=True)])
            for (audit, evs), res in zip(jobs, results, strict=True):
                out_assessments.append(self._apply_fidelity(state, q, claim, audit, evs, res, prompt.sha256))
        if out_assessments:
            q.confidence = 1.0 - sum((a.belief_mass or {"uncertain": 1.0})["uncertain"] for a in out_assessments) / len(out_assessments)
        q.novelty_history.append(mean_nov)
        pending = any(
            a.attribution_fidelity == "not_checked" and a.ref_id in state.metadata.get("claim_refs", {}).get(cid, [])
            for cid in q.target_claim_ids for a in state.citation_audits.values())
        q.status = ("exhausted" if q.attempts >= q.max_attempts else "pending") if pending else (
            "resolved" if q.confidence >= 0.7 else ("exhausted" if q.attempts >= q.max_attempts else "pending"))
        state.last_stage_event_id = self.tracer.last_event_id
        return out_assessments

    def _apply_fidelity(self, state: ResearchRunState, q: SubQuestion, claim, audit, evidences: list[EvidenceItem], res,
                        prompt_sha: str) -> VerificationAssessment:
        cid = claim.claim_id
        doc_key = evidences[0].source_document_key
        ref = state.references[audit.ref_id]
        access = state.metadata.get("access_levels", {}).get(audit.ref_id, audit.content_access_level)
        with self.tracer.span("verifier_synthesizer", "citation_fidelity", "verify", step=state.step) as sp1:
            o: CitationFidelityLLMOutput = res.value
            state.charge(res)
            fidelity, p_s, p_c, p_u = o.attribution_fidelity, o.p_support, o.p_contradict, o.p_uncertain
            if access in ("abstract_only", "metadata_only", "unavailable") and fidelity == "misrepresented_contradicts":
                # Guardia en codigo (ademas del prompt): sin texto completo solo se acusa tergiversacion si el abstract la
                # contradice de forma explicita Y la frase citada aparece textualmente en los pasajes recuperados.
                if not (access == "abstract_only" and o.abstract_explicitly_contradicts
                        and _quote_in_passages(o.contradicting_quote, evidences)):
                    fidelity, p_u, p_c = "unverifiable_paywall", p_u + p_c, 0.0
                    sp1.warn()
            if fidelity == "comparative_reference":
                p_s, p_c, p_u = 0.0, 0.0, 1.0  # cita-comparador: no atribuye contenido; no suma ni resta evidencia
            w = sum(e.credibility_score * e.relevance_score for e in evidences) / len(evidences)
            mass = discounted_mass(p_s, p_c, p_u, w)
            sp1.payload = {"prompt": prompt_sha}
            sp1.metric("latency_ms", res.latency_ms)
            sp1.summarize(f"Fidelidad de {ref.ref_id}: {fidelity} (acceso {access})")
        with self.tracer.span("verifier_synthesizer", "synthesize_assessment", "synthesize", step=state.step) as sp2:
            ctr_ids: list[str] = []
            if fidelity == "misrepresented_contradicts":
                rec = ContradictionRecord(
                    run_id=state.run_id, claim_id=cid, scope="external_conflict", severity="high",
                    description=o.rationale, side_a_ref=claim.supporting_segment_ids[0], side_b_ref=evidences[0].evidence_id,
                    created_by_event_id=sp2.event_id,
                )
                state.contradictions[rec.contradiction_id] = rec
                ctr_ids.append(rec.contradiction_id)
            state.citation_audits[audit.citation_audit_id] = audit.model_copy(update={
                "attribution_fidelity": fidelity, "content_access_level": access,
                "source_excerpt_evidence_id": evidences[0].evidence_id, "rationale": o.rationale,
            })
            prior = claim.current_confidence
            merge_into_ledger(claim.evidence_ledger_by_source, {doc_key: DocMass(
                doc_key, mass, w, w * (p_s + p_c), 0 if access in ("abstract_only", "metadata_only", "unavailable") else 1)})
            total, k_tot, extreme_t = ledger_mass(claim.evidence_ledger_by_source, self._discount(state, cid))
            claim.evaluated_with_evidence_steps += 1
            posterior = 1.0 - total.omega
            status = status_from_mass(total, True, extreme_t)
            a = VerificationAssessment(
                run_id=state.run_id, step=state.step, question_id=q.question_id, claim_ids=[cid],
                verdict_status=status, conclusion_summary=f"Fidelidad de cita: {fidelity}",  # type: ignore[arg-type]
                supporting_evidence_ids=[e.evidence_id for e in evidences] if p_s > p_c else [],
                contradicting_evidence_ids=[e.evidence_id for e in evidences] if p_c > p_s else [],
                contradiction_ids=ctr_ids, prior_confidence=prior, posterior_confidence=posterior,
                belief_mass=total.as_belief_dict(k_tot), entropy_score=shannon_entropy([p_s, 0.0, p_c, p_u]),
                created_by_event_id=sp2.event_id,
            )
            state.assessments[a.assessment_id] = a
            claim.current_confidence = posterior
            claim.verification_status = status  # type: ignore[assignment]
            sp2.set_outputs(a.assessment_id)
            sp2.summarize(f"{status} (fidelidad={fidelity})")
        return a
