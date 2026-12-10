"""CLI ``culsans``: ``culsans audit <archivo>`` (v3.1 A8).

Privacidad (A8.1): los segmentos del documento viajan al proveedor del LLM y las palabras clave a OpenAlex/Crossref/
Semantic Scholar. Por eso procesar archivos FUERA de ``data/samples/`` exige ``--allow-external-llm`` (salvo con un
modelo local OpenAI-compatible en localhost, donde ningun segmento sale de la maquina).
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time
from pathlib import Path

SAMPLES_DIR = Path("data") / "samples"
EXTERNAL_WARNING = (
    "ADVERTENCIA DE PRIVACIDAD: los segmentos del documento se enviaran al proveedor del LLM ({provider}) y las palabras "
    "clave tecnicas de las afirmaciones a OpenAlex/Crossref/Semantic Scholar (y Tavily si hay TAVILY_API_KEY). "
    "Use un endpoint local OpenAI-compatible (CULSANS_LLM_BASE_URL=http://localhost:...) o --internal-only para evitar la consulta externa."
)


# Perfiles de ejecucion. dev = pruebas baratas y rapidas; standard = defecto; final = entrega (evaluacion por afirmacion
# completa: pasos >= afirmaciones). Cualquier bandera explicita (--max-steps, --max-cost-usd, ...) pisa al perfil.
PROFILES: dict[str, dict] = {
    "dev": {"max_steps": 8, "max_cost_usd": 0.50, "max_time_sec": 900.0, "max_claims": 6, "citation_sweep": 0},
    "standard": {"max_steps": 16, "max_cost_usd": 1.50, "max_time_sec": 1800.0, "max_claims": 12, "citation_sweep": 3},
    "final": {"max_steps": 30, "max_cost_usd": 3.00, "max_time_sec": 3600.0, "max_claims": 20, "citation_sweep": 6},
}


def resolve_profile(args) -> dict:
    """Valores efectivos: perfil + banderas explicitas. Devuelve tambien avisos."""
    base = dict(PROFILES[args.profile])
    for k in ("max_steps", "max_cost_usd", "max_time_sec", "max_claims", "citation_sweep"):
        v = getattr(args, k, None)
        if v is not None:
            base[k] = v
    return base


class _WindowsResetNoise(logging.Filter):
    """En Windows (asyncio Proactor) cerrar un socket que el servidor ya cerro imprime ``ConnectionResetError [WinError 10054]`` al
    final de la corrida. Es ruido de limpieza (el resultado ya esta escrito); solo se oculta ese caso exacto."""

    def filter(self, record: logging.LogRecord) -> bool:
        exc = record.exc_info[1] if record.exc_info else None
        text = record.getMessage()
        return not (isinstance(exc, ConnectionResetError) and "_call_connection_lost" in text)


def silence_windows_reset_noise() -> None:
    logging.getLogger("asyncio").addFilter(_WindowsResetNoise())


class PrivacyError(RuntimeError):
    pass


def is_sample(path: Path, root: Path | None = None) -> bool:
    base = (root or Path.cwd()) / SAMPLES_DIR
    try:
        return path.resolve().is_relative_to(base.resolve())
    except (OSError, ValueError):
        return False


def check_privacy(path: Path, *, allow_external_llm: bool, llm_is_local: bool, provider: str, root: Path | None = None) -> str | None:
    """Devuelve la advertencia a mostrar (o None). Lanza PrivacyError si falta el consentimiento explicito."""
    if is_sample(path, root) or llm_is_local:
        return None
    if not allow_external_llm:
        raise PrivacyError(
            f"'{path}' esta fuera de data/samples/: sus segmentos se enviarian al proveedor del LLM ({provider}). "
            "Repita con --allow-external-llm para confirmarlo, o use un modelo local (CULSANS_LLM_BASE_URL=http://localhost:...).")
    return EXTERNAL_WARNING.format(provider=provider)


class CountingLLM:
    """Envuelve el LLM para contar llamadas y tokens."""

    def __init__(self, inner) -> None:
        from culsans_research.usage import UsageTracker

        self.inner, self.calls, self.tokens, self.usage = inner, 0, 0, UsageTracker()

    async def generate(self, **kw):
        r = await self.inner.generate(**kw)
        self.calls += 1
        self.tokens += r.tokens
        self.usage.record(kw.get("task", "?"), r)  # solo suma en memoria: sin llamadas ni espera extra
        return r


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="culsans", description="Verificacion de veracidad de documentos cientificos.")
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("audit", help="audita un documento (.pdf, .md, .txt)")
    a.add_argument("document", type=Path)
    a.add_argument("--llm", help="proveedor/modelo (por defecto CULSANS_LLM_MODEL)")
    a.add_argument("--api-key-env", help="NOMBRE de la variable de entorno con la clave (no la clave)")
    a.add_argument("--base-url", help="endpoint OpenAI-compatible (modelo local)")
    a.add_argument("--allow-external-llm", action="store_true", help="confirma el envio de segmentos al proveedor del LLM")
    a.add_argument("--internal-only", action="store_true", help="sin consultas externas (veredicto como maximo 'inconclusive')")
    a.add_argument("--lang", default="es", help="idioma del dictamen: es (defecto), en, ... o 'same'")
    a.add_argument("--profile", choices=sorted(PROFILES), default="standard",
                   help="dev (barato y rapido, para pruebas) | standard (defecto) | final (entrega: evaluacion de todas las afirmaciones)")
    a.add_argument("--max-steps", type=int, default=None, help="pasos del bucle (por defecto el del perfil)")
    a.add_argument("--max-cost-usd", type=float, default=None, help="techo duro de coste en USD (por defecto el del perfil)")
    a.add_argument("--max-time-sec", type=float, default=None, help="techo de tiempo de pared (por defecto el del perfil)")
    a.add_argument("--max-claims", type=int, default=None, help="maximo de afirmaciones a extraer (por defecto el del perfil)")
    a.add_argument("--citation-sweep", type=int, default=None,
                   help="frases con cita (fuera de las afirmaciones principales) a comprobar contra la obra citada; 0 = apagado "
                        "(por defecto el del perfil: dev 0, standard 3, final 6)")
    a.add_argument("--no-coverage-first", action="store_true",
                   help="desactiva la evaluacion minima por afirmacion (prioriza solo por criticidad; ahorra pasos)")
    a.add_argument("--out-dir", type=Path, default=Path("runs"))
    a.add_argument("--trace", action="store_true", help="imprime tambien el DAG de trazabilidad")
    a.add_argument("--analyze-figures", action="store_true",
                   help="el LLM (con imagen reducida) revisa SOLO las imagenes ambiguas; requiere --allow-external-llm salvo modelo local")
    a.add_argument("--no-cache", action="store_true", help="no usa la cache SQLite de consultas bibliograficas")
    a.add_argument("--seed", type=int, default=0)
    d = sub.add_parser("doctor", help="comprueba el entorno (dependencias, modelo, clave, correo, cache) sin gastar tokens")
    d.add_argument("--llm", help="proveedor/modelo a comprobar (por defecto CULSANS_LLM_MODEL)")
    d.add_argument("--online", action="store_true", help="tambien prueba la conexion a Crossref, OpenAlex y Semantic Scholar")
    return p


async def run_audit(args, llm, cfg_model: str, embedder, embedder_name: str):
    import numpy as np

    from culsans_research.adapters.cache import BibCache
    from culsans_research.adapters.http import CachedHttp
    from culsans_research.adapters.parsers.alt_pdf import available_alt_readers
    from culsans_research.adapters.parsers.pdf import PdfParser
    from culsans_research.adapters.sources.cited_work import CascadeCitedWorkProvider
    from culsans_research.adapters.sources.corpus import OpenAlexCorpusSource, WebSearchSource
    from culsans_research.adapters.sources.crossref_openalex import CrossrefOpenAlexLookup
    from culsans_research.adapters.vector.memory import InMemoryNumpyIndex
    from culsans_research.bibliography.cited_work_source import CitedWorkSource
    from culsans_research.bibliography.gray import HttpUrlChecker
    from culsans_research.domain.state import Budget
    from culsans_research.ingestion.registry import FormatRegistry
    from culsans_research.math_core.bandits import ThompsonBandit
    from culsans_research.math_core.priors import bandit_priors
    from culsans_research.orchestration.engine import CulsansEngine

    eff = resolve_profile(args)
    path: Path = args.document
    fmt = {".pdf": "pdf", ".md": "markdown", ".txt": "txt"}.get(path.suffix.lower())
    if fmt is None:
        raise SystemExit(f"Formato no soportado: {path.suffix} (use .pdf, .md o .txt)")
    payload = path.read_bytes() if fmt == "pdf" else path.read_text(encoding="utf-8")
    cache = None if args.no_cache else BibCache()
    http = CachedHttp(cache=cache, timeout=8.0, retries=2)
    ft_http = CachedHttp(cache=cache, timeout=12.0, retries=1)
    ext, lookup, checker, secondary = {}, None, None, None
    if not args.internal_only:
        ext["academic_corpus"] = OpenAlexCorpusSource(http)
        ext["cited_work_fulltext"] = CitedWorkSource(CascadeCitedWorkProvider(ft_http))
        web = WebSearchSource.from_env(http)
        if web is not None:
            ext["web_search"] = web
        lookup = CrossrefOpenAlexLookup(contact_email=None)
        checker = HttpUrlChecker(http)
        from culsans_research.adapters.sources.semantic_scholar import SemanticScholarLookup

        secondary = SemanticScholarLookup(http)
    engine = CulsansEngine(
        llm=llm, embedder=embedder, index=InMemoryNumpyIndex(),
        bandit=ThompsonBandit(np.random.default_rng(args.seed), gamma=0.93, priors=bandit_priors()),
        external_sources=ext, lookup=lookup, budget=Budget(max_steps=eff["max_steps"], max_cost_usd=eff["max_cost_usd"], max_time_sec=eff["max_time_sec"]),
        max_claims=eff["max_claims"], coverage_first=not args.no_coverage_first, citation_sweep=eff["citation_sweep"],
        registry=FormatRegistry([PdfParser()]), alt_readers=available_alt_readers(), llm_model=cfg_model,
        internal_only=args.internal_only, url_checker=checker, analyze_figures=args.analyze_figures, secondary_lookup=secondary, output_language=args.lang, embedder_name=embedder_name,
    )
    run_id = f"{path.stem}_{time.strftime('%Y%m%d-%H%M%S')}"
    try:
        return await engine.run(payload, path.name, fmt, run_id=run_id)
    finally:
        for c in (lookup, ):
            if c is not None:
                await c._client.aclose()
        await http.aclose()
        await ft_http.aclose()
        if cache is not None:
            cache.close()


def cmd_audit(args) -> int:
    from culsans_research.adapters.embeddings.bge import build_embedder
    from culsans_research.adapters.llm.factory import build_llm
    from culsans_research.adapters.parsers.pdf import ScannedPDFUnsupportedError
    from culsans_research.config import ConfigError, load_config
    from culsans_research.reporting import configure_utf8_stdout, print_report, write_run_outputs

    configure_utf8_stdout()
    from culsans_research.config import load_passthrough_env

    load_passthrough_env()  # TAVILY_API_KEY / CULSANS_CONTACT_EMAIL desde ~/.culsans/.env (solo nombres, nunca valores)
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    silence_windows_reset_noise()
    if not args.document.exists():
        print(f"No existe el archivo: {args.document}", file=sys.stderr)
        return 2
    try:
        cfg = load_config(model=args.llm, api_key_env=args.api_key_env, base_url=args.base_url)
        if cfg.provider == "mock":
            raise ConfigError("No hay LLM real configurado (CULSANS_LLM_MODEL). Use --llm anthropic/claude-sonnet-5-5 "
                              "o defina CULSANS_LLM_MODEL y CULSANS_LLM_API_KEY en ~/.culsans/.env (ver docs/DEMO.md).")
        if not cfg.is_local:
            cfg.require_key()
        if args.analyze_figures and not cfg.is_local and not args.allow_external_llm:
            raise PrivacyError("--analyze-figures envia imagenes del documento (posibles fotos de personas) al proveedor del LLM: "
                               "requiere --allow-external-llm (o un modelo local).")
        warning = check_privacy(args.document, allow_external_llm=args.allow_external_llm, llm_is_local=cfg.is_local,
                                provider=cfg.provider)
        llm = CountingLLM(build_llm(cfg))
    except (ConfigError, NotImplementedError, PrivacyError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    if warning:
        print(warning, file=sys.stderr)
    embedder, ename = build_embedder()
    eff = resolve_profile(args)
    print(f"Modelo: {cfg.model} | embeddings: {ename} | perfil={args.profile} max-steps={eff['max_steps']} "
          f"max-claims={eff['max_claims']} max-cost=${eff['max_cost_usd']}", file=sys.stderr)
    if eff["max_steps"] < eff["max_claims"] and not args.no_coverage_first:
        print(f"Aviso: max-steps ({eff['max_steps']}) < max-claims ({eff['max_claims']}): no alcanza para evaluar todas las afirmaciones.",
              file=sys.stderr)
    t0 = time.perf_counter()
    try:
        state, verdict, tracer = asyncio.run(run_audit(args, llm, cfg.model, embedder, ename))
    except ScannedPDFUnsupportedError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 3
    state.metadata["usage"] = llm.usage.summarize(cfg.model, tracer.events)
    jp, mp = write_run_outputs(verdict, tracer, state, args.out_dir)
    print_report(verdict, tracer, args.trace, state)
    print(f"\nLLM: {llm.calls} llamadas, ~{llm.tokens} tokens, coste ${state.cost_usd:.4f}, {time.perf_counter() - t0:.0f} s")
    print(f"Dictamen: {jp}\nInforme : {mp}")
    return 0


def cmd_doctor(args) -> int:
    from culsans_research.doctor import exit_code, render, run_checks
    from culsans_research.reporting import configure_utf8_stdout

    configure_utf8_stdout()
    checks = run_checks(model=args.llm, online=args.online)
    print(render(checks))
    return exit_code(checks)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "audit":
        return cmd_audit(args)
    if args.command == "doctor":
        return cmd_doctor(args)
    return 2  # pragma: no cover


if __name__ == "__main__":
    raise SystemExit(main())
