"""LLM SIMULADO para la golden suite: detector guionado por reglas (no conoce el manifest de errores sembrados).

Compara cifras y polaridad textual igual que lo haria un verificador razonable; permite ejecutar la suite en CI sin red."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from culsans_research.adapters.llm.mock import DeterministicMockLLM, HashEmbedder
from culsans_research.adapters.vector.memory import InMemoryNumpyIndex
from culsans_research.bibliography.cited_work_source import CitedWorkSource
from culsans_research.bibliography.gray import UrlCheck
from culsans_research.domain.state import Budget
from culsans_research.math_core.bandits import ThompsonBandit
from culsans_research.orchestration.engine import CulsansEngine
from culsans_research.ports.sources import CitedPassages, WorkMetadata
from tests.integration.fakes import evs_in, segs_in

FIXTURE = Path(__file__).parent / "fixtures" / "clean_paper.md"
RETRACTED_DOI = "10.1016/s0140-6736(97)11096-0"
WORKS = {
    "10.1038/real.2021.1": WorkMetadata("10.1038/real.2021.1", "Latency reduction in method Z", ["Smith, J.", "Lee, K."], 2021),
    "10.1000/lee.2019": WorkMetadata("10.1000/lee.2019", "Evaluation protocol for latency studies", ["Lee, K."], 2019),
    "10.1126/stable.2020": WorkMetadata("10.1126/stable.2020", "Stable latency under load", ["Brown, T."], 2020),
    RETRACTED_DOI: WorkMetadata(RETRACTED_DOI, "Ileal-lymphoid-nodular hyperplasia, non-specific colitis, and pervasive developmental disorder in children",
                                ["Wakefield, A. J.", "Murch, S. H.", "Anthony, A."], 1998, integrity="retracted",
                                retraction_details="Retracted 2010"),
}
PASSAGES = {
    "10.1038/real.2021.1": "El metodo Z mejora la precision (+3 puntos) frente a todos los baselines evaluados.",
    "10.1000/lee.2019": "Protocolo de evaluacion con validacion cruzada y semillas fijas.",
    "10.1126/stable.2020": "La latencia permanece estable bajo carga sostenida.",
    RETRACTED_DOI: "Texto del articulo retractado.",
}
POS, NEG = ("mejora", "aumenta", "supera"), ("empeora", "disminuye")


class Lookup:
    async def by_identifier(self, x):
        return WORKS.get(x.lower())

    async def search(self, title, first_author, year):
        return []


class Provider:
    async def passages_for(self, canonical_id, query, top_k=15):
        t = PASSAGES.get(canonical_id.lower())
        return CitedPassages("full_text", [t] if t else [])


class Checker:
    async def check(self, url):
        return UrlCheck("live", "HTTP 200") if "badging" in url else UrlCheck("dead", "sin respuesta")


def _polarity(t: str) -> int:
    t = t.lower()
    return 1 if any(w in t for w in POS) else -1 if any(w in t for w in NEG) else 0


def detector_llm() -> DeterministicMockLLM:
    def profiler(system, user):
        return {"detected_language": "es", "document_type": "empirical_study", "structure_confidence": 0.9,
                "executive_summary": "Metodo Z", "core_thesis_or_objective": "Z reduce latencia"}

    def claims(system, user):
        out = []
        for sid, text in segs_in(user).items():
            if m := re.search(r"N=\d+ muestras", text):
                out.append({"statement": f"El analisis uso {m.group(0)}", "claim_type": "metric_or_value",
                            "supporting_segment_ids": [sid], "verbatim_anchor": m.group(0), "criticality": 0.9})
            for sent in re.split(r"(?<=[.!?])\s+", text):
                if (cm := re.search(r"\[(\d+)\]", sent)) and not sent.startswith("|"):
                    out.append({"statement": sent.strip(), "claim_type": "citation_attribution", "supporting_segment_ids": [sid],
                                "verbatim_anchor": sent.strip().rstrip("."), "criticality": 0.85,
                                "cited_ref_markers": [f"[{cm.group(1)}]"]})
        return {"claims": out}

    def verifier(system, user):
        cid = re.search(r"- ID: (clm_\w+)", user).group(1)
        stmt = re.search(r'- Enunciado: "(.*)"', user).group(1)
        n = re.search(r"N=(\d+)", stmt)
        origin = re.search(r"Segmentos origen en el paper: \[([^\]]*)\]", user).group(1).strip("'\" ")
        judg, ctr = [], []
        for ev_id, locator, text in evs_in(user):
            nums = set(re.findall(r"\d+", text))
            if n and "|" in text and nums:
                if n.group(1) not in nums:
                    judg.append({"evidence_id": ev_id, "scope_match": "full", "scope_notes": "misma muestra",
                                 "p_support": 0.05, "p_contradict": 0.9, "p_uncertain": 0.05})
                    ctr.append({"evidence_id": ev_id, "scope": "internal_inconsistency", "severity": "high",
                                "exact_discrepancy": f"Conclusion N={n.group(1)} vs Tabla {sorted(nums)}", "side_a_ref": origin,
                                "side_b_ref": locator})
                else:
                    judg.append({"evidence_id": ev_id, "scope_match": "full", "scope_notes": "coincide",
                                 "p_support": 0.9, "p_contradict": 0.0, "p_uncertain": 0.1})
            else:
                judg.append({"evidence_id": ev_id, "scope_match": "partial", "scope_notes": "tangencial",
                             "p_support": 0.1, "p_contradict": 0.0, "p_uncertain": 0.9})
        return {"claim_id": cid, "judgements": judg, "detected_contradictions": ctr,
                "aggregate_status": "contradicted" if ctr else "insufficient_evidence"}

    def fidelity(system, user):
        ref = re.search(r"REFERENCIA: (ref_\w+)", user).group(1)
        cid = re.search(r"claim (clm_\w+)\)", user).group(1)
        stmt = re.search(r'\(claim clm_\w+\): "(.*)"', user).group(1)
        evs = [(m.group(1), "", m.group(2).strip()) for m in re.finditer(r"\[(ev_\w+)\] (.*?)\n---", user, re.DOTALL)]
        passage = " ".join(e[2] for e in evs)
        a, b = _polarity(stmt), _polarity(passage)
        bad = a and b and a != b
        return {"ref_id": ref, "claim_id": cid, "attribution_fidelity": "misrepresented_contradicts" if bad else "faithful",
                "cited_passage_evidence_ids": [e[0] for e in evs], "p_support": 0.05 if bad else 0.8,
                "p_contradict": 0.9 if bad else 0.0, "p_uncertain": 0.05 if bad else 0.2, "rationale": "polaridad opuesta" if bad else "coincide"}

    def verdict(system, user):
        data = json.loads(re.search(r"EPISTÉMICAS \(Dempster-Shafer / Entropía\): (\[.*\])\n", user).group(1))
        return {"overall_verdict_label": "solid_and_consistent", "executive_judgment": "Dictamen simulado",
                "methodological_assessment": "n/a",
                "claim_evaluations": [{"claim_id": c["claim_id"], "statement": c["statement"],
                                       "status": "insufficient_evidence", "rationale": "ver expediente",
                                       "supporting_segment_ids": c["supporting_segment_ids"],
                                       "supporting_evidence_ids": c["supporting_evidence_ids"],
                                       "contradiction_ids": c["contradiction_ids"]} for c in data],
                "open_questions_and_gaps": [], "critic_notes": []}

    return DeterministicMockLLM({"document_profiler_v1": profiler, "claim_extractor_v1": claims, "scientific_verifier_v1": verifier,
                                 "citation_fidelity_v1": fidelity, "verdict_synthesizer_critic_v1": verdict})


def make_engine(seed: int = 0, max_steps: int = 16) -> CulsansEngine:
    return CulsansEngine(
        llm=detector_llm(), embedder=HashEmbedder(baseline=1.0), index=InMemoryNumpyIndex(),
        bandit=ThompsonBandit(np.random.default_rng(seed), gamma=0.93),
        external_sources={"cited_work_fulltext": CitedWorkSource(Provider())}, lookup=Lookup(), url_checker=Checker(),
        budget=Budget(max_steps=max_steps))
