"""Agente 2: busqueda hibrida (BM25 + densa) -> RRF -> MMR con memoria -> novedad marginal.

Por brazo (v3.1): document_segments BM25 10 + denso 10 -> RRF -> MMR 5; dataset_tables 10 -> MMR 4;
cited_work_fulltext 15 -> MMR 4; academic_corpus 15 -> RRF -> MMR 5; web_search 8 -> MMR 4."""

from __future__ import annotations

import asyncio

import numpy as np

from culsans_research.adapters.sources.corpus import ExternalCorpusUnavailableError, extract_keywords
from culsans_research.agents.llm_utils import call_validated
from culsans_research.domain.llm_outputs import KeywordQuery
from culsans_research.domain.schemas import EvidenceItem, RoutingDecision, SubQuestion
from culsans_research.domain.state import ResearchRunState
from culsans_research.math_core.credibility import credibility_score
from culsans_research.math_core.matching import token_set_ratio
from culsans_research.math_core.ranking import (
    bm25_scores,
    cosine_matrix,
    mmr_select,
    novelty,
    rank_by_scores,
    rrf,
    tokenize,
)
from culsans_research.ports.llm import EmbeddingPort, StructuredLLMPort
from culsans_research.ports.sources import Candidate, RetrievalSourcePort
from culsans_research.ports.storage import VectorIndexPort
from culsans_research.tracing import TraceRecorder

# (k por rama lexica/densa, resultados finales tras MMR)
SOURCE_CONFIG: dict[str, tuple[int, int]] = {
    "document_segments": (10, 5), "dataset_tables": (10, 4), "cited_work_fulltext": (15, 4),
    "academic_corpus": (15, 5), "web_search": (8, 4),
}
EXTERNAL = {"cited_work_fulltext", "academic_corpus", "web_search"}
EXTERNAL_FETCH_DEADLINE_SEC = 90.0
INTERNAL_POOL = 60  # segmentos locales considerados antes de BM25/denso


def relevance_rho(cos: float) -> float:
    """rho_i = clip[0,1]((cos(v_c, v_ei) - 0.20) / 0.55)."""
    return float(min(1.0, max(0.0, (cos - 0.20) / 0.55)))


def relax_terms(text: str, corpus: list[list[str]], n: int = 3) -> list[str]:
    """Los ``n`` terminos de mayor IDF (sobre los segmentos del documento) de la consulta; politica de 0 candidatos."""
    import math

    terms = [t for t in dict.fromkeys(extract_keywords(text, n=40, min_n=3))]
    N = max(1, len(corpus))
    df = {t: sum(1 for d in corpus if t in d) for t in terms}
    idf = {t: math.log(1.0 + (N - df[t] + 0.5) / (df[t] + 0.5)) for t in terms}
    return sorted(terms, key=lambda t: (-idf[t], -len(t), t))[:n]


class RetrieverRankerAgent:
    def __init__(
        self, tracer: TraceRecorder, sources: dict[str, RetrievalSourcePort], embedder: EmbeddingPort,
        index: VectorIndexPort, top_k: int = 20, fused_k: int = 12, final_k: int = 5, mmr_lambda: float = 0.7,
        rrf_k: int = 60, llm: StructuredLLMPort | None = None,
    ) -> None:
        self.tracer, self.sources, self.embedder, self.index = tracer, sources, embedder, index
        self.top_k, self.fused_k, self.final_k, self.lam, self.rrf_k = top_k, fused_k, final_k, mmr_lambda, rrf_k
        self.llm = llm
        self._emb_cache: dict[str, np.ndarray] = {}  # texto -> vector: los segmentos propios se repiten en cada paso
        self.last_fetch_empty = False
        self.last_unavailable: str | None = None

    async def _embed_cached(self, texts: list[str]) -> np.ndarray:
        """Embebe solo los textos nuevos. En la corrida real con bge-m3 en CPU, re-embeber ~40 segmentos propios en cada paso
        costaba ~60 s por paso de document_segments."""
        import hashlib

        keys = [hashlib.sha1(t.encode("utf-8", "replace")).hexdigest() for t in texts]
        missing = [i for i, k in enumerate(keys) if k not in self._emb_cache]
        if missing:
            uniq = list(dict.fromkeys(keys[i] for i in missing))
            first = {keys[i]: texts[i] for i in missing}
            vecs = await self.embedder.embed([first[k] for k in uniq])
            for k, v in zip(uniq, vecs, strict=True):
                self._emb_cache[k] = np.asarray(v)
        return np.stack([self._emb_cache[k] for k in keys])

    def _filters(self, state: ResearchRunState, q: SubQuestion) -> dict:
        claims = [state.claims[c] for c in q.target_claim_ids]
        used = {e.locator for e in state.evidence.values() if e.question_id == q.question_id}
        exclude = {s for c in claims for s in c.supporting_segment_ids}
        flt: dict = {"inquiry_kind": q.inquiry_kind, "exclude_segment_ids": sorted(exclude), "exclude_locators": sorted(used),
                     "keywords_text": " ".join(c.statement for c in claims)}
        if q.inquiry_kind == "citation_verification":
            pending, done, retracted = [], [], []
            for c in claims:
                for rid in state.metadata.get("claim_refs", {}).get(c.claim_id, []):
                    for a in state.citation_audits.values():
                        if a.ref_id == rid and a.canonical_doi_or_id:  # retractados tambien: se leen igual
                            (pending if a.attribution_fidelity == "not_checked" else done).append(a.canonical_doi_or_id)
                            if a.integrity_status == "retracted":
                                retracted.append(a.canonical_doi_or_id)
            # lote: hasta 3 referencias PENDIENTES (sin fidelidad comprobada) por paso; si no quedan, se releen las ya vistas
            ordered = list(dict.fromkeys(pending)) or list(dict.fromkeys(done))
            flt["canonical_ids"] = ordered[:3]
            flt["retracted_ids"] = sorted(set(retracted))  # veto de retractacion: su evidencia no pesa (C=0)
        return flt

    async def _keywords(self, state: ResearchRunState, q: SubQuestion, text: str) -> list[str]:
        """Consultas externas siempre en ingles: heuristica si el documento es EN; si no, traduccion por LLM."""
        cache = state.metadata.setdefault("keywords", {})
        if q.question_id in cache:
            return cache[q.question_id]
        kws = extract_keywords(text)
        lang = (state.profile.detected_language if state.profile else "en").lower()
        if self.llm is not None and not lang.startswith("en"):
            try:
                res = await call_validated(
                    self.llm, task="query_keywords_v1", response_model=KeywordQuery,
                    system="Convierte la afirmacion en 3 a 6 palabras clave tecnicas EN INGLES para buscar literatura "
                           "academica: sin signos de puntuacion ni verbos meta (show, propose, study...).",
                    user=text[:1500])
                state.charge(res)
                out = [k.strip().lower() for k in res.value.keywords if k.strip()]  # type: ignore[attr-defined]
                kws = out[:6] or kws
            except Exception:  # noqa: BLE001 - sin traduccion se usa la heuristica
                pass
        cache[q.question_id] = kws
        return kws

    def _drop_audited(self, state: ResearchRunState, cands: list[Candidate]) -> list[Candidate]:
        """La obra auditada nunca puede ser su propia evidencia externa (titulo o DOI/arXiv)."""
        aud = state.metadata.get("audited", {})
        ids = {str(i).lower() for i in aud.get("ids", [])}
        titles = [t for t in aud.get("titles", []) if t]
        keep = []
        for c in cands:
            if c.origin_scope == "external_source":
                if c.locator.lower() in ids or (c.document_key or "").lower() in ids:
                    continue
                title = c.extra.get("title") or c.content.split(". ")[0]
                if any(token_set_ratio(title, t) >= 0.92 for t in titles):
                    continue
            keep.append(c)
        return keep

    async def _fetch(self, state, source, query, flt, k) -> list[Candidate]:
        excl = set(flt["exclude_locators"])
        if source.source_id in EXTERNAL:
            try:  # tope por consulta externa: pasos de 410 s y 137 s por APIs lentas en una corrida real
                got = await asyncio.wait_for(source.fetch_candidates(query, flt, k), EXTERNAL_FETCH_DEADLINE_SEC)
            except TimeoutError:
                state.metadata.setdefault("external_timeouts", []).append(source.source_id)
                got = []
        else:
            got = await source.fetch_candidates(query, flt, k)
        return [c for c in self._drop_audited(state, got) if c.locator not in excl]

    async def retrieve(
        self, state: ResearchRunState, q: SubQuestion, decision: RoutingDecision
    ) -> list[EvidenceItem]:
        self.last_fetch_empty, self.last_unavailable = False, None
        source = self.sources[decision.selected_source_id]
        sid = source.source_id
        k_each, final_k = SOURCE_CONFIG.get(sid, (self.top_k // 2, self.final_k))
        claims = [state.claims[c] for c in q.target_claim_ids]
        claim_text = " ".join(c.statement for c in claims)
        query = q.question_text + " " + claim_text
        flt = self._filters(state, q)
        scope = {"run_id": state.run_id}
        if sid in EXTERNAL:
            flt["keywords"] = await self._keywords(state, q, flt["keywords_text"])
        pool = INTERNAL_POOL if sid in ("document_segments", "dataset_tables") else k_each

        # --- 1. lexical_bm25 ---
        with self.tracer.span("retriever_ranker", "lexical_bm25", "retrieve", step=state.step,
                              caused_by=state.last_stage_event_id, inputs=[decision.decision_id, q.question_id]) as sp1:
            try:
                cands = await self._fetch(state, source, query, flt, pool)
                if not cands:  # politica de 0 candidatos: relajar a los 3 terminos de mayor IDF y reintentar UNA vez
                    corpus = [tokenize(s.text) for s in state.segments.values()]
                    terms = relax_terms(flt["keywords_text"], corpus)
                    sp1.warn()
                    cands = await self._fetch(state, source, " ".join(terms), {**flt, "keywords": terms}, pool)
            except ExternalCorpusUnavailableError as e:
                self.last_unavailable = sid
                sp1.warn()
                sp1.summarize(f"Corpus externo NO disponible ({e}); no se simula contraste")
                state.last_stage_event_id = self.tracer.last_event_id
                self.last_fetch_empty = True
                return []
            bm = bm25_scores(tokenize(query), [tokenize(c.content) for c in cands]) if cands else np.zeros(0)
            bm_rank = rank_by_scores(list(range(len(cands))), list(bm))[:k_each]
            sp1.metric("n_candidates", len(cands))
            sp1.summarize(f"{len(cands)} candidatos de {sid}")
        if not cands:
            self.last_fetch_empty = True
            with self.tracer.span("retriever_ranker", "empty_fetch", "retrieve", step=state.step) as spw:
                spw.warn()
                spw.summarize(f"0 candidatos en {sid} tras relajar la consulta a los 3 terminos de mayor IDF")
            state.last_stage_event_id = self.tracer.last_event_id
            return []

        # --- 2. dense_search ---
        with self.tracer.span("retriever_ranker", "dense_search", "retrieve", step=state.step) as sp2:
            vecs = await self._embed_cached([query, claim_text] + [c.content for c in cands])
            qv, cv_claim, cv = vecs[0], vecs[1], vecs[2:]
            dense = cosine_matrix(qv, cv)[0]
            claim_cos = cosine_matrix(cv_claim, cv)[0]
            dense_rank = rank_by_scores(list(range(len(cands))), list(dense))[:k_each]
            sp2.summarize(f"Embeddings densos de {len(cands)} candidatos")

        # --- 3. rrf_fusion ---
        with self.tracer.span("retriever_ranker", "rrf_fusion", "transform", step=state.step) as sp3:
            fused = rrf([bm_rank, dense_rank], k=self.rrf_k)
            sp3.metric("n_fused", len(fused))
            sp3.summarize(f"Fusionados {len(bm_rank)} hits BM25 + {len(dense_rank)} densos -> {len(fused)} unicos (k={self.rrf_k})")
        fused_idx = [i for i, _ in fused]
        rrf_score = dict(fused)

        # --- 4. mmr_and_novelty ---
        with self.tracer.span("retriever_ranker", "mmr_and_novelty", "transform", step=state.step) as sp4:
            memory = await self.index.vectors(scope)
            memory = memory if len(memory) else None
            sel = mmr_select(cv[fused_idx], qv, final_k, self.lam, memory)
            chosen = [fused_idx[j] for j in sel]
            if q.inquiry_kind == "citation_verification":  # al menos 1 pasaje por cada referencia del lote
                seen = {cands[i].document_key for i in chosen}
                for i in sorted(fused_idx, key=lambda i: -float(claim_cos[i])):
                    if cands[i].document_key not in seen:
                        chosen.append(i)
                        seen.add(cands[i].document_key)
            out: list[EvidenceItem] = []
            for i in chosen:
                c = cands[i]
                meta = c.metadata
                if meta.tier == "internal_document" and meta.inquiry_kind is None:
                    meta = type(meta)(**{**meta.__dict__, "inquiry_kind": q.inquiry_kind})
                ev = EvidenceItem(
                    run_id=state.run_id, step=state.step, question_id=q.question_id, source_id=sid,
                    origin_scope=c.origin_scope, locator=c.locator, supporting_segment_ids=c.supporting_segment_ids,
                    content=c.content, relevance_score=relevance_rho(float(claim_cos[i])),
                    ranker_score=float(rrf_score[i]), credibility_score=credibility_score(meta),
                    novelty_score=novelty(cv[i], memory), embedding_ref=None, created_by_event_id=sp4.event_id,
                )
                ev.embedding_ref = ev.evidence_id
                ev.source_document_key = c.document_key or ("internal_document" if c.origin_scope == "internal_document" else c.locator.split("#")[0])
                ev.access_level = c.extra.get("access_level")
                if c.extra.get("access_level"):
                    for a in state.citation_audits.values():
                        if a.canonical_doi_or_id == c.extra.get("canonical_id"):
                            state.metadata.setdefault("access_levels", {})[a.ref_id] = c.extra["access_level"]
                state.evidence[ev.evidence_id] = ev
                out.append(ev)
            if out:
                await self.index.upsert(
                    [e.evidence_id for e in out], np.stack([cv[i] for i in chosen]),
                    [{"run_id": state.run_id, "source_id": sid, "origin_scope": e.origin_scope} for e in out],
                )
            sp4.set_outputs(*[e.evidence_id for e in out])
            sp4.metric("mean_novelty", float(np.mean([e.novelty_score for e in out])) if out else 0.0)
            sp4.summarize(f"MMR (lambda={self.lam}) -> {len(out)} evidencias; novedad vs memoria previa")
        state.last_stage_event_id = self.tracer.last_event_id
        return out
