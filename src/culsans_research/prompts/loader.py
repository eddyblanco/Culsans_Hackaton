"""Carga de prompts versionados (YAML + Jinja2). El hash SHA-256 se registra en TraceEvent.payload_hash."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import cache
from importlib import resources

import yaml
from jinja2 import StrictUndefined
from jinja2.sandbox import SandboxedEnvironment

_ENV = SandboxedEnvironment(undefined=StrictUndefined, autoescape=False, trim_blocks=True, lstrip_blocks=True)


@dataclass(frozen=True)
class PromptTemplate:
    name: str
    version: str
    system: str
    user: str

    @property
    def sha256(self) -> str:
        return hashlib.sha256((self.system + "\n---\n" + self.user).encode()).hexdigest()

    def render(self, **ctx) -> tuple[str, str]:
        return _ENV.from_string(self.system).render(**ctx), _ENV.from_string(self.user).render(**ctx)


@cache
def load_prompt(name: str, version: str = "v1") -> PromptTemplate:
    text = resources.files("culsans_research.prompts").joinpath(version, f"{name}.yaml").read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    return PromptTemplate(name=data["name"], version=version, system=data["system"].strip(), user=data["user"].strip())
