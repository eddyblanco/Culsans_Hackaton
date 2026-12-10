"""Configuracion del LLM y su API key, fuera del repositorio.

Precedencia (gana el primero): argumentos > variables de entorno > ``.env`` del repo > ``~/.culsans/.env``.
Variables: CULSANS_LLM_MODEL (``proveedor/modelo``, p. ej. anthropic/claude-sonnet-5-5, openai/gpt-4o,
ollama/llama3), CULSANS_LLM_API_KEY, CULSANS_LLM_BASE_URL (opcional).
La clave es ``SecretStr``: no aparece en repr/str/logs.
"""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, SecretStr

LOCAL_PROVIDERS = ("ollama", "local", "mock")
LOCAL_HOSTS = ("localhost", "127.0.0.1", "[::1]", "::1")


class ConfigError(RuntimeError):
    pass


def user_config_path() -> Path:
    return Path.home() / ".culsans" / ".env"


def _parse_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError:
        return out
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
            v = v[1:-1]
        out[k.strip().removeprefix("export ").strip()] = v
    return out


class LLMConfig(BaseModel):
    model: str = "mock/mock"
    api_key: SecretStr = SecretStr("")
    base_url: str | None = None

    @property
    def provider(self) -> str:
        return self.model.split("/", 1)[0].lower()

    @property
    def model_name(self) -> str:
        return self.model.split("/", 1)[-1]

    @property
    def is_local(self) -> bool:
        """True si ningun dato sale de la maquina: proveedor local o endpoint en localhost."""
        if self.base_url:
            from urllib.parse import urlparse

            return (urlparse(self.base_url).hostname or "") in LOCAL_HOSTS
        return self.provider in LOCAL_PROVIDERS

    def require_key(self) -> str:
        if self.provider not in LOCAL_PROVIDERS and not self.api_key.get_secret_value():
            raise ConfigError(
                f"Falta la API key para '{self.provider}'. Defina CULSANS_LLM_API_KEY (variable de entorno, "
                f".env en la raiz del repo o {user_config_path()}); vea .env.example. "
                "Nunca la escriba en la linea de comandos ni la suba a GitHub."
            )
        return self.api_key.get_secret_value()


def load_config(
    *,
    model: str | None = None,
    api_key: str | None = None,
    api_key_env: str | None = None,
    base_url: str | None = None,
    project_root: Path | None = None,
    environ: dict[str, str] | None = None,
) -> LLMConfig:
    env = dict(os.environ if environ is None else environ)
    layers = [
        env,
        _parse_env_file((project_root or Path.cwd()) / ".env"),
        _parse_env_file(user_config_path()),
    ]

    def get(name: str) -> str | None:
        return next((d[name] for d in layers if d.get(name)), None)

    key = api_key
    if not key and api_key_env:
        key = env.get(api_key_env)
        if not key:
            raise ConfigError(f"La variable de entorno '{api_key_env}' no esta definida o esta vacia.")
    key = key or get("CULSANS_LLM_API_KEY") or ""
    return LLMConfig(
        model=model or get("CULSANS_LLM_MODEL") or "mock/mock",
        api_key=SecretStr(key),
        base_url=base_url or get("CULSANS_LLM_BASE_URL"),
    )


PASSTHROUGH_VARS = ("TAVILY_API_KEY", "CULSANS_CONTACT_EMAIL", "OPENALEX_API_KEY", "SEMANTIC_SCHOLAR_API_KEY",
                    "CULSANS_LLM_TEMPERATURE", "CULSANS_LLM_MAX_TOKENS", "HF_TOKEN", "HF_HUB_OFFLINE")


def load_passthrough_env(project_root: Path | None = None, environ: dict[str, str] | None = None) -> list[str]:
    """Carga en el entorno del proceso las variables no-LLM (Tavily, correo de contacto) desde ``.env`` del repo o
    ``~/.culsans/.env`` si aun no estan definidas. Devuelve solo los NOMBRES cargados (nunca los valores)."""
    env = os.environ if environ is None else environ
    layers = [_parse_env_file((project_root or Path.cwd()) / ".env"), _parse_env_file(user_config_path())]
    loaded = []
    for name in PASSTHROUGH_VARS:
        if not env.get(name):
            val = next((d[name] for d in layers if d.get(name)), None)
            if val:
                env[name] = val
                loaded.append(name)
    return loaded
