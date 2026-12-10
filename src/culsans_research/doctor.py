"""``culsans doctor``: comprueba el entorno antes de gastar tokens. Nunca imprime claves ni valores secretos."""

from __future__ import annotations

import importlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path

OK, WARN, FAIL = "OK", "AVISO", "FALLO"


@dataclass
class Check:
    name: str
    status: str
    detail: str


def _module(name: str, needed_for: str, required: bool) -> Check:
    try:
        importlib.import_module(name)
        return Check(f"módulo {name}", OK, needed_for)
    except Exception as e:  # noqa: BLE001 - cualquier fallo de import cuenta
        return Check(f"módulo {name}", FAIL if required else WARN, f"no disponible ({type(e).__name__}); {needed_for}")


def run_checks(model: str | None = None, environ: dict[str, str] | None = None, online: bool = False,
               home: Path | None = None) -> list[Check]:
    from culsans_research.config import ConfigError, load_config, user_config_path
    from culsans_research.pricing import price_for

    env = dict(os.environ if environ is None else environ)
    out: list[Check] = []
    v = sys.version_info
    out.append(Check("Python", OK if v >= (3, 11) else FAIL, f"{v.major}.{v.minor}.{v.micro} (se requiere >= 3.11)"))
    out.append(_module("pydantic", "esquemas", True))
    out.append(_module("pypdf", "leer PDF (pip install -e .[pdf])", True))
    out.append(_module("httpx", "consultas a Crossref/OpenAlex (pip install -e .[sources])", True))
    out.append(_module("anthropic", "proveedor Anthropic (pip install -e .[llm])", False))
    out.append(_module("sentence_transformers", "embeddings bge-m3; sin él se usa un respaldo simple (pip install -e .[embeddings])", False))
    try:
        cfg = load_config(model=model, environ=env)
        if cfg.provider == "mock":
            out.append(Check("modelo LLM", FAIL, "sin CULSANS_LLM_MODEL (ej.: anthropic/claude-sonnet-5-5)"))
        else:
            pin, pout = price_for(cfg.model)
            out.append(Check("modelo LLM", OK, f"{cfg.model} (precio en pricing.yaml: ${pin}/${pout} por M tokens)"))
            has_key = bool(cfg.api_key.get_secret_value())
            if cfg.is_local:
                out.append(Check("clave LLM", OK, "modelo local: no hace falta"))
            else:
                out.append(Check("clave LLM", OK if has_key else FAIL,
                                 "definida (no se muestra)" if has_key else f"falta CULSANS_LLM_API_KEY (o {user_config_path()})"))
    except ConfigError as e:
        out.append(Check("modelo LLM", FAIL, str(e)))
    email = env.get("CULSANS_CONTACT_EMAIL")
    if not email:
        cfgp = (home or Path.home()) / ".culsans" / ".env"
        try:
            email = "CULSANS_CONTACT_EMAIL" in cfgp.read_text(encoding="utf-8-sig") or None
        except OSError:
            email = None
    out.append(Check("CULSANS_CONTACT_EMAIL", OK if email else WARN,
                     "definido" if email else "sin él se omite Unpaywall (texto completo de obras citadas)"))
    out.append(Check("TAVILY_API_KEY", OK if env.get("TAVILY_API_KEY") else WARN,
                     "definida" if env.get("TAVILY_API_KEY") else "opcional: activa la búsqueda web"))
    cache_dir = (home or Path.home()) / ".cache" / "culsans"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        probe = cache_dir / ".doctor"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        out.append(Check("caché local", OK, str(cache_dir)))
    except OSError as e:
        out.append(Check("caché local", WARN, f"no se puede escribir en {cache_dir} ({type(e).__name__}); use --no-cache"))
    if online:
        out += _online_checks()
    return out


def _online_checks() -> list[Check]:
    import httpx

    res: list[Check] = []
    for name, url in (("Crossref", "https://api.crossref.org/works?rows=0"), ("OpenAlex", "https://api.openalex.org/works?per-page=1"),
                      ("Semantic Scholar", "https://api.semanticscholar.org/graph/v1/paper/search?query=test&limit=1")):
        try:
            r = httpx.get(url, timeout=8.0, headers={"User-Agent": "culsans-doctor"})
            res.append(Check(f"red: {name}", OK if r.status_code < 400 else WARN, f"HTTP {r.status_code}"))
        except httpx.HTTPError as e:
            res.append(Check(f"red: {name}", FAIL, type(e).__name__))
    return res


def render(checks: list[Check]) -> str:
    lines = [f"{c.status:<6} {c.name:<24} {c.detail}" for c in checks]
    bad = sum(c.status == FAIL for c in checks)
    lines.append("")
    lines.append("Todo listo para auditar." if not bad else f"{bad} problema(s) por resolver antes de auditar.")
    return "\n".join(lines)


def exit_code(checks: list[Check]) -> int:
    return 1 if any(c.status == FAIL for c in checks) else 0
