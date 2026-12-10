"""Bucle principal: ingesta -> perfil -> claims -> bibliografia -> [planner -> retriever -> verifier -> reward -> stopper] -> dictamen."""

from __future__ import annotations

import re
import time

from culsans_research.adapters.sources.internal import DatasetTableSource, InternalSegmentSource, has_tables
from culsans_research.agents.planner_router import PlannerRouterAgent
from culsans_research.agents.retriever_ranker import RetrieverRankerAgent
from culsans_research.agents.stopper_critic import StopperCriticAgent
from culsans_research.agents.verifier_synthesizer import VerifierSynthesizerAgent
from culsans_research.bibliography.extractor import CitationContextLinker, ReferenceExtractor
from culsans_research.bibliography.resolver import ReferenceResolver
from culsans_research.bibliography.sweep import add_sweep_claims
from culsans_research.domain.schemas import ScientificVerdict, new_id
from culsans_research.domain.state import Budget, ResearchRunState
from culsans_research.ingestion.crosscheck import check_numeric_consistency
from culsans_research.ingestion.load_report import DEGRADED_STRUCTURE_CONFIDENCE, build_load_report
from culsans_research.ingestion.profiler import ClaimExtractor, DocumentProfiler
from culsans_research.ingestion.registry import FormatRegistry
from culsans_research.math_core.priors import bandit_priors
from culsans_research.orchestration.rewards import RewardConfig, compute_reward
from culsans_research.ports.bandits import BanditPolicyPort
from culsans_research.ports.llm import EmbeddingPort, StructuredLLMPort
from culsans_research.ports.sources import BibliographicLookupPort, RetrievalSourcePort
from culsans_research.ports.storage import VectorIndexPort
from culsans_research.tracing import TraceRecorder


class CulsansEngine:
    def __init__(
        self, *, llm: StructuredLLMPort, embedder: EmbeddingPort, index: VectorIndexPort, bandit: BanditPolicyPort,
        external_sources: dict[str, RetrievalSourcePort] | None = None, lookup: BibliographicLookupPort | None = None,
        budget: Budget | None = None, reward_cfg: RewardConfig | None = None, registry: FormatRegistry | None = None,
        alt_readers: list | None = None, llm_model: str = "default", internal_only: bool = False,
        max_empty_fetches_per_run: int = 6, url_checker=None, output_language: str = "es", embedder_name: str = "",
        analyze_figures: bool = False, secondary_lookup=None, max_claims: int = 15, coverage_first: bool = True,
        citation_sweep: int = 0,
    ) -> None:
        self.llm, self.embedder, self.index, self.bandit = llm, embedder, index, bandit
        self.external = dict(external_sources or {})
        self.lookup = lookup
        self.budget = budget or Budget()
        self.reward_cfg = reward_cfg or RewardConfig()
        self.registry = registry or FormatRegistry()
        self.alt_readers = list(alt_readers or [])  # segundo lector (PyMuPDF4LLM <-> Docling) si structure_confidence < 0.45
        self.llm_model, self.internal_only = llm_model, internal_only
        self.url_checker, self.output_language, self.embedder_name = url_checker, output_language, embedder_name
        self.analyze_figures = analyze_figures
        self.max_claims, self.coverage_first, self.citation_sweep = max_claims, coverage_first, citation_sweep
        self.secondary_lookup = secondary_lookup  # 3.a fuente de resolucion (Semantic Scholar)
        self.max_empty_fetches = max_empty_fetches_per_run  # cortafuegos de la politica de 0 candidatos
        priors = getattr(bandit, "priors", None)
        if priors is not None and not priors:
            bandit.priors = bandit_priors()  # type: ignore[attr-defined]  # matriz de priors v3.1

    async def run(
        self, payload: str | bytes, filename: str = "document.md", raw_format: str = "markdown", run_id: str | None = None
    ) -> tuple[ResearchRunState, ScientificVerdict, TraceRecorder]:
        run_id = run_id or new_id("run")
        t0 = time.monotonic()
        tracer = TraceRecorder(run_id)
        state = ResearchRunState(run_id=run_id, budget=self.budget, model_name=self.llm_model)
        state.metadata["internal_only"] = self.internal_only
        state.metadata["output_language"] = self.output_language
        state.metadata["embedder"] = self.embedder_name
        state.metadata["coverage_first"] = self.coverage_first

        # ---- Fase 0: ingesta (raiz del DAG) ----
        with tracer.span("ingestion", "hash_and_parse", "read", step=0) as sp:
            raw = self.registry.build_input(run_id, filename, raw_format, payload)
            segs = await self.registry.parse(raw, payload)
            state.document = raw
            state.segments = {s.segment_id: s for s in segs}
            for seg in segs:
                seg.created_by_event_id = sp.event_id
            sp.set_outputs(raw.document_id, *state.segments)
            sp.payload = {"content_hash": raw.content_hash}
            sp.summarize(f"Documento {raw.content_hash[:12]}... -> {len(segs)} segmentos")
        state.last_stage_event_id = tracer.last_event_id

        await DocumentProfiler(tracer, self.llm).profile(state)
        await self._review_figures(state, tracer, payload)
        self._load_report(state, tracer, len(payload))
        await self._improve_structure(state, tracer, raw, payload)
        for seg in state.segments.values():  # segmentos nuevos (figuras, lector alterno): ligados al ultimo evento de ingesta
            if seg.created_by_event_id is None:
                seg.created_by_event_id = state.last_stage_event_id or tracer.last_event_id
        await ClaimExtractor(tracer, self.llm, max_claims=self.max_claims).extract(state)
        ReferenceExtractor(tracer).extract(state)
        add_sweep_claims(state, tracer, self.citation_sweep)  # frases con cita fuera del tope de afirmaciones (E3)
        CitationContextLinker(tracer).link(state)
        check_numeric_consistency(state, tracer)  # cifras distintas entre secciones, sin LLM (E1)
        if self.lookup is not None and not self.internal_only and state.references:
            await ReferenceResolver(tracer, self.lookup, url_checker=self.url_checker, secondary=self.secondary_lookup).audit(state)

        segs = list(state.segments.values())
        state.metadata["audited"] = self._audited_identity(state)
        sources: dict[str, RetrievalSourcePort] = {"document_segments": InternalSegmentSource(segs)}
        if has_tables(segs):  # el brazo dataset_tables se habilita solo si el documento tiene tablas/ecuaciones/figuras
            sources["dataset_tables"] = DatasetTableSource(segs)
        if not self.internal_only:
            sources.update(self.external)
        planner = PlannerRouterAgent(tracer, self.bandit, list(sources), coverage_first=self.coverage_first)
        retriever = RetrieverRankerAgent(tracer, sources, self.embedder, self.index, llm=self.llm)
        verifier = VerifierSynthesizerAgent(tracer, self.llm)
        stopper = StopperCriticAgent(tracer, self.llm)
        planner.decompose(state)

        # ---- Bucle iterativo ----
        empty_fetches = 0
        while True:
            state.elapsed_sec = time.monotonic() - t0
            stop = stopper.decide(state)
            if stop.stop:
                break
            picked = planner.select(state)
            if picked is None:
                stop = type(stop)(True, "novelty_decay", "sin subpreguntas pendientes (agotadas)")
                break
            q, decision = picked
            tokens_before, t_step = state.tokens_used, time.monotonic()
            tried: set[str] = set()
            bandit_updated = False  # el brazo ya recibio su r_t=0 por fetch vacio: no se actualiza dos veces
            while True:
                evidences = await retriever.retrieve(state, q, decision)
                if retriever.last_unavailable:  # corpus externo caido: se deshabilita el brazo (nunca se simula)
                    planner.disabled.add(retriever.last_unavailable)
                    state.metadata["external_unavailable"] = True
                if retriever.last_fetch_empty and empty_fetches < self.max_empty_fetches:
                    # 0 candidatos tras relajar: r_t=0, cambio inmediato al siguiente brazo permitido SIN contar el paso
                    empty_fetches += 1
                    self.bandit.update(decision.selected_source_id, 0.0, decision.context_features)
                    decision.reward_assigned = 0.0
                    bandit_updated = True
                    tried.add(decision.selected_source_id)
                    nxt = planner.route(state, q, exclude=tried)
                    if nxt is not None:
                        decision = nxt
                        bandit_updated = False
                        continue
                break
            await verifier.verify(state, q, evidences)
            latency_ms = (time.monotonic() - t_step) * 1000.0
            reward = compute_reward(
                [e.relevance_score for e in evidences], [e.novelty_score for e in evidences],
                [e.credibility_score for e in evidences], latency_ms, state.tokens_used - tokens_before, self.reward_cfg,
            )
            if not bandit_updated:
                self.bandit.update(decision.selected_source_id, reward, decision.context_features)
                decision.reward_assigned = reward
            with tracer.span("orchestrator", "step_timing", "transform", step=state.step,
                             caused_by=state.last_stage_event_id) as spt:  # tiempo por paso en el trace
                spt.metric("step_seconds", latency_ms / 1000.0)
                spt.metric("step_tokens", float(state.tokens_used - tokens_before))
                spt.summarize(f"Paso {state.step}: {latency_ms / 1000.0:.1f} s, {state.tokens_used - tokens_before} tokens "
                              f"({decision.selected_source_id}, {q.inquiry_kind})")
            state.last_stage_event_id = tracer.last_event_id
            if evidences:  # un paso sin candidatos no es una ronda de novedad 0: no contamina el decaimiento
                state.round_novelty.append(sum(e.novelty_score for e in evidences) / len(evidences))
            state.step += 1

        state.elapsed_sec = time.monotonic() - t0
        verdict = await stopper.compile_verdict(state, stop)
        for e in tracer.events:
            state.add_event(e)
        return state, verdict, tracer

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _audited_identity(state: ResearchRunState) -> dict:
        """Titulo e identificadores de la obra auditada, para que nunca se contraste consigo misma."""
        segs = sorted(state.segments.values(), key=lambda s: s.order_index)
        head = " ".join(s.text for s in segs[:6] if s.content_type != "reference_entry")[:4000]
        ids = [m.group(0).lower() for m in re.finditer(r"10\.\d{4,9}/[^\s\"<>]+[^\s\"<>.,;)]", head, re.IGNORECASE)]
        ids += [f"arxiv:{m.group(1)}" for m in re.finditer(r"arxiv[:\s]*(\d{4}\.\d{4,5})", head, re.IGNORECASE)]
        fn = state.document.source_uri_or_filename if state.document else ""
        m = re.search(r"(\d{4}\.\d{4,5})", fn)
        if m:
            ids.append(f"arxiv:{m.group(1)}")
        titles = [segs[0].heading_path[0]] if segs and segs[0].heading_path else []
        if segs and not titles:
            titles = [segs[0].text.split("\n")[0][:200]]
        return {"titles": titles, "ids": sorted(set(ids))}

    async def _review_figures(self, state: ResearchRunState, tracer: TraceRecorder, payload) -> None:
        """--analyze-figures: el LLM revisa SOLO las imagenes ambiguas (raster); lo descartado pierde sus segmentos."""
        inv = None
        for p in self.registry.parsers:
            inv = getattr(p, "last_inventory", None) or inv
        if inv is None or not self.analyze_figures or not isinstance(payload, bytes):
            return
        from culsans_research.ingestion.figures import review_with_llm

        with tracer.span("ingestion", "review_figures", "verify", step=0, caused_by=state.last_stage_event_id) as sp:
            n = await review_with_llm(payload, inv, self.llm, state)
            gone = {i.id for i in inv.items if i.relevance == "discarded"}
            state.segments = {k: s for k, s in state.segments.items() if s.metadata.get("figure_id") not in gone}
            self.registry.last_parse_stats["figures"] = inv.summary()
            sp.metric("n_reviewed", float(n))
            sp.summarize(f"{n} figuras ambiguas revisadas con LLM (imagen reducida)")
        state.last_stage_event_id = tracer.last_event_id

    def _load_report(self, state: ResearchRunState, tracer: TraceRecorder, source_chars: int) -> None:
        """Informe de carga: si falta texto o hay referencias sospechosas se advierte y se baja structure_confidence."""
        rep = build_load_report(list(state.segments.values()), self.registry.last_parse_stats, source_chars)
        state.metadata["load_report"] = rep
        with tracer.span("ingestion", "load_report", "read", step=0, caused_by=state.last_stage_event_id) as sp:
            sp.metric("text_coverage", rep["text_coverage"])
            sp.metric("references_well_formed", float(rep["references_well_formed"]))
            sp.summarize(f"Carga: {rep['segments']} segmentos, {rep['references_well_formed']}/{rep['references']} referencias bien formadas, "
                         f"cobertura de texto {rep['text_coverage']:.0%}")
            if rep["warnings"]:
                sp.warn()
        state.last_stage_event_id = tracer.last_event_id
        if rep["degraded"] and state.profile is not None and state.profile.structure_confidence > DEGRADED_STRUCTURE_CONFIDENCE:
            state.profile.structure_confidence = DEGRADED_STRUCTURE_CONFIDENCE

    async def _improve_structure(self, state: ResearchRunState, tracer: TraceRecorder, raw, payload) -> None:
        """structure_confidence < 0.45 => segundo lector; si persiste, la etiqueta global se limita a promising_with_caveats."""
        assert state.profile is not None
        if state.profile.structure_confidence >= 0.45:
            return
        best = state.profile.structure_confidence
        readers = [r for r in self.alt_readers if r.supports(raw.raw_format, raw.mime_type)]
        if not readers:
            with tracer.span("ingestion", "alt_reader_skipped", "read", step=0, caused_by=state.last_stage_event_id) as sp:
                sp.warn()
                sp.summarize("structure_confidence < 0.45 y sin segundo lector instalado (pip install -e .[readers]); se omite")
        for r in readers:
            old_segments, old_profile = state.segments, state.profile
            with tracer.span("ingestion", "alt_reader", "transform", step=0, caused_by=state.last_stage_event_id) as sp:
                try:
                    new = await r.parse(raw, payload)
                except Exception as e:  # noqa: BLE001 - un lector opcional que falla no detiene la auditoria
                    sp.warn()
                    sp.summarize(f"segundo lector {type(r).__name__} fallo: {type(e).__name__}")
                    continue
                state.segments = {s.segment_id: s for s in new}
                sp.set_outputs(*state.segments)
                sp.summarize(f"Reintento con {type(r).__name__}: {len(new)} segmentos")
            state.last_stage_event_id = tracer.last_event_id
            await DocumentProfiler(tracer, self.llm).profile(state)
            assert state.profile is not None
            if state.profile.structure_confidence > best:
                best = state.profile.structure_confidence
            else:
                state.segments, state.profile = old_segments, old_profile
            if best >= 0.45:
                break
        if best < 0.45:
            state.metadata["label_cap"] = "promising_with_caveats"
