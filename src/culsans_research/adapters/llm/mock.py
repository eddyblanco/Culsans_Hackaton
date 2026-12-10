"""LLM determinista para pruebas/replay y embedder por hashing (sin red, sin dependencias de modelos)."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from typing import Any

import numpy as np
from pydantic import BaseModel

from culsans_research.ports.llm import LLMResponse

Handler = Callable[[str, str], BaseModel | dict[str, Any]]


class DeterministicMockLLM:
    """``handlers[task](system, user)`` devuelve el modelo (o un dict que se valida). Registra las llamadas.

    Una lista en lugar de callable se consume en orden (replay). Los tokens se estiman por palabras.
    """

    def __init__(self, handlers: dict[str, Handler | list[BaseModel | dict[str, Any]]]) -> None:
        self.handlers = handlers
        self.calls: list[dict[str, str]] = []

    async def generate(self, *, task: str, system: str, user: str, response_model: type, images: list[bytes] | None = None) -> LLMResponse:
        self.calls.append({"task": task, "system": system, "user": user, "n_images": str(len(images or []))})
        h = self.handlers.get(task)
        if h is None:
            raise KeyError(f"MockLLM sin handler para la tarea {task!r}")
        out = h.pop(0) if isinstance(h, list) else h(system, user)
        value = out if isinstance(out, response_model) else response_model.model_validate(out)
        return LLMResponse(value=value, tokens=(len(system.split()) + len(user.split())), latency_ms=5.0)


class HashEmbedder:
    """Bolsa de palabras hasheada a ``dim`` dimensiones, normalizada L2. Determinista."""

    def __init__(self, dim: int = 256, baseline: float = 0.0) -> None:
        """``baseline`` > 0 anade un componente comun a todos los vectores: simula la similitud semantica base de un
        modelo real (cos' = (cos + b^2) / (1 + b^2)). Solo para demos sin modelo; tests y flujo real no lo usan."""
        self.dim, self.baseline = dim, baseline

    async def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim))
        for i, t in enumerate(texts):
            for tok in re.findall(r"\w+", t.lower()):
                h = int.from_bytes(hashlib.sha256(tok.encode()).digest()[:4], "big")
                out[i, h % self.dim] += 1.0 if (h >> 31) & 1 else -1.0
            n = np.linalg.norm(out[i])
            if n > 0:
                out[i] /= n
            if self.baseline:
                out[i] = out[i] + self.baseline * (np.ones(self.dim) / np.sqrt(self.dim))
                out[i] /= np.linalg.norm(out[i])
        return out
