"""Dobles de prueba deterministas: LLM guionado, lookup bibliografico y proveedor de texto citado."""

from __future__ import annotations

import json
import re

from culsans_research.adapters.llm.mock import DeterministicMockLLM
from culsans_research.ports.sources import CitedPassages, WorkMetadata

DOC = """# Efecto del farmaco X sobre la latencia

Introduccion. Trabajos previos sugieren un efecto [3].

## Resumen

Evaluamos el farmaco X en N=120 pacientes. Segun Smith et al. (2021) [1] el farmaco X reduce la latencia un 40% de forma demostrada.

## Metodos

Estudio observacional correlacional, sin grupo control aleatorizado.

## Resultados

Tabla 2: N=200 pacientes incluidos en el analisis final, latencia media 12 ms.

## Conclusiones

Concluimos que el farmaco X causa la reduccion de latencia.

## Referencias

[1] Smith, J., Lee, K. (2021). Latency reduction in drug X. Nature. doi:10.1038/real.2021.1
[2] Ghostwriter, A. (2020). Quantum banana gradients for protein folding. Journal of Nowhere.
[3] Old, P. (2015). Early claims about drug X latency. Retracted Journal. doi:10.1000/ret.2015
"""

WORKS = {
    "10.1038/real.2021.1": WorkMetadata("10.1038/real.2021.1", "Latency reduction in drug X", ["Smith, J.", "Lee, K."], 2021),
    "10.1000/ret.2015": WorkMetadata("10.1000/ret.2015", "Early claims about drug X latency", ["Old, P."], 2015,
                                     integrity="retracted", retraction_details="Retracted 2017: data fabrication"),
}


class FakeLookup:
    async def by_identifier(self, doi_or_id: str):
        return WORKS.get(doi_or_id)

    async def search(self, title, first_author, year):
        return list(WORKS.values())


class FakeCitedProvider:
    def __init__(self, access: str = "full_text") -> None:
        self.access = access

    async def passages_for(self, canonical_id: str, query: str, top_k: int = 3) -> CitedPassages:
        return CitedPassages(self.access, ["En nuestro estudio la reduccion de latencia fue p = 0.14, no significativa."])


def segs_in(user: str) -> dict[str, str]:
    return {m.group(1): m.group(2).strip() for m in re.finditer(r"\[(seg_\w+) \|[^\]]*\]\n(.*?)\n---", user, re.DOTALL)}


def evs_in(user: str) -> list[tuple[str, str, str]]:
    return [(m.group(1), m.group(2), m.group(3).strip())
            for m in re.finditer(r"\[(ev_\w+) \|[^\]]*locator=([^ \]|]+)[^\]]*\]\n(.*?)\n---", user, re.DOTALL)]


def build_llm(*, verdict_label="solid_and_consistent", scope_match="full", access_fidelity="misrepresented_contradicts") -> DeterministicMockLLM:
    def profiler(system, user):
        return {"detected_language": "es", "document_type": "empirical_study", "structure_confidence": 0.9,
                "executive_summary": "Estudio sobre el farmaco X", "core_thesis_or_objective": "X reduce la latencia"}

    def claims(system, user):
        s = segs_in(user)
        find = lambda kw: next(i for i, t in s.items() if kw in t)
        abstract, concl = find("N=120"), find("Concluimos")
        intro = find("Trabajos previos")
        return {"claims": [
            {"statement": "El estudio incluyo N=120 pacientes", "claim_type": "metric_or_value",
             "supporting_segment_ids": [abstract], "verbatim_anchor": "N=120 pacientes", "criticality": 0.9},
            {"statement": "Smith et al. (2021) demostraron una reduccion de latencia del 40%", "claim_type": "citation_attribution",
             "supporting_segment_ids": [abstract], "verbatim_anchor": "reduce la latencia un 40%", "criticality": 0.8,
             "cited_ref_markers": ["[1]"]},
            {"statement": "El farmaco X causa la reduccion de latencia", "claim_type": "implication",
             "supporting_segment_ids": [concl], "verbatim_anchor": "causa la reduccion de latencia", "criticality": 0.6},
            {"statement": "Trabajos previos sugieren un efecto", "claim_type": "citation_attribution",
             "supporting_segment_ids": [intro], "verbatim_anchor": "sugieren un efecto [3]", "criticality": 0.5,
             "cited_ref_markers": ["[3]"]},
        ]}

    def verifier(system, user):
        cid = re.search(r"- ID: (clm_\w+)", user).group(1)
        origin = re.search(r"Segmentos origen en el paper: \[([^\]]*)\]", user).group(1).strip("'\" ")
        judgements, contradictions = [], []
        for ev_id, locator, text in evs_in(user):
            if "N=200" in text and "N=120" in user:
                judgements.append({"evidence_id": ev_id, "scope_match": scope_match, "scope_notes": "misma muestra",
                                   "p_support": 0.05, "p_contradict": 0.85, "p_uncertain": 0.10})
                contradictions.append({"evidence_id": ev_id, "scope": "internal_inconsistency", "severity": "high",
                                       "exact_discrepancy": "Resumen N=120 vs Tabla 2 N=200", "side_a_ref": origin, "side_b_ref": locator})
            elif "correlacional" in text and "causa" in user:
                judgements.append({"evidence_id": ev_id, "scope_match": "full", "scope_notes": "metodo vs conclusion",
                                   "p_support": 0.05, "p_contradict": 0.8, "p_uncertain": 0.15})
                contradictions.append({"evidence_id": ev_id, "scope": "method_vs_claim", "severity": "medium",
                                       "exact_discrepancy": "diseno correlacional vs conclusion causal", "side_a_ref": origin, "side_b_ref": locator})
            else:
                judgements.append({"evidence_id": ev_id, "scope_match": "partial", "scope_notes": "tangencial",
                                   "p_support": 0.1, "p_contradict": 0.0, "p_uncertain": 0.9})
        agg = "contradicted" if contradictions else "insufficient_evidence"
        return {"claim_id": cid, "judgements": judgements, "detected_contradictions": contradictions, "aggregate_status": agg}

    def fidelity(system, user):
        ref = re.search(r"REFERENCIA: (ref_\w+)", user).group(1)
        cid = re.search(r"claim (clm_\w+)\)", user).group(1)
        evs = evs_in(user)
        if "Smith" not in user:  # el resto de citas se atribuyen fielmente
            return {"ref_id": ref, "claim_id": cid, "attribution_fidelity": "faithful",
                    "cited_passage_evidence_ids": [e[0] for e in evs], "p_support": 0.8, "p_contradict": 0.0, "p_uncertain": 0.2,
                    "rationale": "coincide"}
        return {"ref_id": ref, "claim_id": cid, "attribution_fidelity": access_fidelity,
                "cited_passage_evidence_ids": [e[0] for e in evs], "p_support": 0.05, "p_contradict": 0.9, "p_uncertain": 0.05,
                "rationale": "El trabajo citado reporta p=0.14 (no significativo)"}

    def verdict(system, user):
        data = json.loads(re.search(r"EPISTÉMICAS \(Dempster-Shafer / Entropía\): (\[.*\])\n", user).group(1))
        return {
            "overall_verdict_label": verdict_label, "executive_judgment": "Dictamen de prueba",
            "methodological_assessment": "Diseno correlacional con conclusion causal; citas problematicas.",
            "claim_evaluations": [
                {"claim_id": c["claim_id"], "statement": c["statement"],
                 "status": "contradicted" if c["status"] == "contradicted" else "insufficient_evidence" if c["status"] in ("unverified", "insufficient_evidence") else c["status"],
                 "rationale": "ver expediente",
                 "supporting_segment_ids": c["supporting_segment_ids"], "supporting_evidence_ids": c["supporting_evidence_ids"],
                 "contradiction_ids": c["contradiction_ids"]} for c in data],
            "open_questions_and_gaps": ["Replicar con grupo control"], "critic_notes": ["Auditoria automatica de prueba"],
        }

    return DeterministicMockLLM({
        "document_profiler_v1": profiler, "claim_extractor_v1": claims, "scientific_verifier_v1": verifier,
        "citation_fidelity_v1": fidelity, "verdict_synthesizer_critic_v1": verdict,
    })
