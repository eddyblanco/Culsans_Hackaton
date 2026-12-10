"""v3.1 A8: CLI culsans, privacidad, informe runs/ y segundo lector."""

import json

import numpy as np
import pytest

from culsans_research import cli
from culsans_research.config import LLMConfig
from culsans_research.reporting import bar, render_report_md, write_run_outputs
from tests.integration.fakes import DOC, build_llm
from tests.integration.test_full_cycle import make_engine


def test_parser_flags_and_defaults():
    a = cli.build_parser().parse_args(["audit", "x.pdf", "--allow-external-llm", "--internal-only", "--lang", "same",
                                       "--max-steps", "7", "--max-cost-usd", "0.5"])
    assert a.command == "audit" and a.allow_external_llm and a.internal_only and a.lang == "same"
    assert a.max_steps == 7 and a.max_cost_usd == 0.5
    d = cli.build_parser().parse_args(["audit", "x.md"])
    assert d.lang == "es" and d.profile == "standard" and not d.allow_external_llm
    assert cli.resolve_profile(d) == cli.PROFILES["standard"]


def test_privacy_gate(tmp_path):
    (tmp_path / "data" / "samples").mkdir(parents=True)
    inside, outside = tmp_path / "data" / "samples" / "a.pdf", tmp_path / "otro.pdf"
    assert cli.check_privacy(inside, allow_external_llm=False, llm_is_local=False, provider="anthropic", root=tmp_path) is None
    with pytest.raises(cli.PrivacyError, match="--allow-external-llm"):
        cli.check_privacy(outside, allow_external_llm=False, llm_is_local=False, provider="anthropic", root=tmp_path)
    warn = cli.check_privacy(outside, allow_external_llm=True, llm_is_local=False, provider="anthropic", root=tmp_path)
    assert "OpenAlex" in warn and "anthropic" in warn
    # modelo local: ningun segmento sale de la maquina
    assert cli.check_privacy(outside, allow_external_llm=False, llm_is_local=True, provider="ollama", root=tmp_path) is None


def test_llm_config_local_detection():
    assert LLMConfig(model="ollama/llama3").is_local
    assert LLMConfig(model="openai/x", base_url="http://localhost:11434/v1").is_local
    assert not LLMConfig(model="openai/x", base_url="https://api.openai.com/v1").is_local
    assert not LLMConfig(model="anthropic/claude-sonnet-5-5").is_local


def test_main_rejects_external_file_without_flag(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CULSANS_LLM_MODEL", "anthropic/claude-sonnet-5-5")
    monkeypatch.setenv("CULSANS_LLM_API_KEY", "test-key-not-real")
    f = tmp_path / "paper.md"
    f.write_text("# T\n\ntexto", encoding="utf-8")
    assert cli.main(["audit", str(f)]) == 2
    assert "--allow-external-llm" in capsys.readouterr().err
    assert cli.main(["audit", str(tmp_path / "no_existe.pdf")]) == 2


async def test_report_and_run_outputs(tmp_path):
    state, verdict, tracer = await make_engine().run(DOC, "paper.md", "markdown", run_id="run_rep")
    md = render_report_md(verdict, tracer, state)
    assert "# Informe de auditoría Culsans" in md and "🔴" in md  # semaforo del veredicto mayor
    assert "Cobertura de afirmaciones críticas" in md and "░" in md or "█" in md
    assert "## Afirmaciones" in md and "## Bibliografía" in md and "Anexo: DAG" in md
    assert md.count("| Estado |") == 1
    jp, mp = write_run_outputs(verdict, tracer, state, tmp_path / "runs")
    assert jp.name == "run_rep_verdict.json" and mp.name == "run_rep_report.md"
    data = json.loads(jp.read_text(encoding="utf-8"))
    for k in ("claim_verification_coverage", "critical_claim_coverage", "external_contrast_ratio", "audit_complete",
              "bibliography_verification_sufficient"):
        assert k in data
    # las notas del critico no se repiten
    assert len(verdict.critic_notes) == len(set(verdict.critic_notes))


def test_bar_and_gitignore():
    assert bar(0.5, 10) == "█████░░░░░ 50%" and bar(0, 4).startswith("░░░░")
    from pathlib import Path

    assert "runs/" in (Path(__file__).resolve().parents[2] / ".gitignore").read_text()


async def test_verdict_language_is_passed_to_the_prompt():
    eng = make_engine()
    eng.output_language = "en"
    await eng.run(DOC, "p.md", "markdown", run_id="r_en")
    last = [c for c in eng.llm.calls if c["task"] == "verdict_synthesizer_critic_v1"][-1]
    assert "IDIOMA DEL DICTAMEN: English" in last["user"]


class FakeAltReader:
    def __init__(self):
        self.calls = 0

    def supports(self, raw_format, mime_type):
        return True

    async def parse(self, raw, payload):
        from culsans_research.ingestion.segmenter import segment_text

        self.calls += 1
        return segment_text(raw.document_id, payload if isinstance(payload, str) else payload.decode())


async def test_low_structure_confidence_retries_second_reader_then_caps_label():
    llm = build_llm()
    prof = llm.handlers["document_profiler_v1"]
    llm.handlers["document_profiler_v1"] = lambda s, u: {**prof(s, u), "structure_confidence": 0.30}
    reader = FakeAltReader()
    eng = make_engine(llm=llm)
    eng.alt_readers = [reader]
    state, verdict, tracer = await eng.run(DOC, "p.md", "markdown", run_id="r_low")
    assert reader.calls == 1
    assert state.metadata["label_cap"] == "promising_with_caveats"
    assert verdict.overall_verdict_label in ("promising_with_caveats", "major_contradictions_or_gaps", "inconclusive")
    # sin segundo lector instalado: se omite con aviso y tambien se limita
    eng2 = make_engine(llm=build_llm())
    llm2 = eng2.llm
    llm2.handlers["document_profiler_v1"] = lambda s, u: {**prof(s, u), "structure_confidence": 0.30}
    state2, _, tr2 = await eng2.run(DOC, "p.md", "markdown", run_id="r_low2")
    assert state2.metadata["label_cap"] == "promising_with_caveats"
    assert any(e.substage == "alt_reader_skipped" and e.status == "warning" for e in tr2.events)


def test_theoretical_paper_method_rigor_prefers_internal_logic():
    from culsans_research.agents.planner_router import THEORETICAL_METHOD_TEMPLATE, PlannerRouterAgent
    from culsans_research.domain.schemas import DocumentUnderstandingProfile, SubQuestion
    from culsans_research.domain.state import ResearchRunState
    from culsans_research.math_core.bandits import ThompsonBandit
    from culsans_research.tracing import TraceRecorder

    st = ResearchRunState(run_id="r")
    st.profile = DocumentUnderstandingProfile(document_id="d", run_id="r", detected_language="en", document_type="theoretical_paper",
                                              structure_confidence=0.9, executive_summary="x", core_thesis_or_objective="y",
                                              created_by_event_id="e")
    pl = PlannerRouterAgent(TraceRecorder("r"), ThompsonBandit(np.random.default_rng(0)), ["document_segments", "academic_corpus"])
    q = SubQuestion(run_id="r", target_claim_ids=["c"], question_text="q", inquiry_kind="method_rigor", priority=0.5,
                    created_by_event_id="e", attempts=1)
    assert pl.options_for(st, q, set()) == ["document_segments"]
    assert "lógicamente consistente" in THEORETICAL_METHOD_TEMPLATE
    assert "lógicamente" in pl._question_text(st, "method_rigor", "S")
    q.attempts = 2
    assert "academic_corpus" in pl.options_for(st, q, set())


def test_embedder_falls_back_to_hash_with_explicit_degradation_label(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name in ("sentence_transformers", "fastembed"):
            raise ImportError(name)
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    from culsans_research.adapters.embeddings.bge import build_embedder

    emb, name = build_embedder()
    assert name.startswith("hash (degradado") and "embeddings" in name
    from culsans_research.adapters.llm.mock import HashEmbedder

    assert isinstance(emb, HashEmbedder)


async def test_hash_embedder_baseline_raises_cosine_floor():
    from culsans_research.adapters.llm.mock import HashEmbedder

    a, b = await HashEmbedder(baseline=1.0).embed(["alpha beta", "gamma delta"])
    c, d = await HashEmbedder().embed(["alpha beta", "gamma delta"])
    assert float(a @ b) > float(c @ d) + 0.3


def test_windows_connection_reset_noise_is_filtered_but_other_asyncio_errors_are_not():
    import logging

    f = cli._WindowsResetNoise()
    noise = logging.LogRecord("asyncio", logging.ERROR, "x", 1, "Exception in callback _ProactorBasePipeTransport._call_connection_lost()",
                              None, (ConnectionResetError, ConnectionResetError(10054, "reset"), None))
    other = logging.LogRecord("asyncio", logging.ERROR, "x", 1, "Task exception was never retrieved", None,
                              (ValueError, ValueError("x"), None))
    assert f.filter(noise) is False and f.filter(other) is True
