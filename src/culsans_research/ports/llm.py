"""StructuredLLMPort y EmbeddingPort."""

from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar

import numpy as np
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class LLMResponse(Generic[T]):
    value: T
    tokens: int = 0
    latency_ms: float = 0.0
    input_tokens: int = 0  # desglose opcional para costear (si 0, ``tokens`` se factura como entrada)
    output_tokens: int = 0


class StructuredLLMPort(Protocol):
    """Salida tipada: el adaptador valida contra ``response_model`` (con reintentos) antes de devolver.

    ``task`` identifica el prompt (p. ej. ``scientific_verifier_v1``) para ruteo por niveles y para mocks.
    """

    async def generate(
        self, *, task: str, system: str, user: str, response_model: type[T], images: list[bytes] | None = None
    ) -> LLMResponse[T]: ...


class EmbeddingPort(Protocol):
    async def embed(self, texts: list[str]) -> np.ndarray: ...
