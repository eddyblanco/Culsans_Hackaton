"""Llamada estructurada con validacion semantica y reintentos con retroalimentacion (max 2)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from culsans_research.ports.llm import StructuredLLMPort

T = TypeVar("T", bound=BaseModel)


class LLMValidationError(RuntimeError):
    pass


@dataclass
class LLMCallResult:
    value: BaseModel
    tokens: int
    latency_ms: float
    attempts: int
    input_tokens: int = 0
    output_tokens: int = 0


async def call_validated(
    llm: StructuredLLMPort,
    *,
    task: str,
    system: str,
    user: str,
    response_model: type[T],
    validator: Callable[[T], None] | None = None,
    max_retries: int = 2,
    images: list[bytes] | None = None,
) -> LLMCallResult[T]:
    """El ``validator`` lanza ValueError si el LLM referencia ids inexistentes; el error se devuelve al LLM."""
    feedback = ""
    tokens, latency, tin, tout = 0, 0.0, 0, 0
    for attempt in range(1, max_retries + 2):
        try:
            extra = {"images": images} if images else {}
            resp = await llm.generate(
                task=task, system=system, user=user + feedback, response_model=response_model, **extra
            )
            tokens += resp.tokens
            latency += resp.latency_ms
            tin += resp.input_tokens
            tout += resp.output_tokens
            if validator is not None:
                validator(resp.value)
            return LLMCallResult(resp.value, tokens, latency, attempt, tin, tout)
        except (ValueError, ValidationError) as exc:  # ValidationError hereda de ValueError
            feedback = f"\n\nTU RESPUESTA ANTERIOR FUE RECHAZADA: {exc}\nCorrige y responde de nuevo."
            last = exc
    raise LLMValidationError(f"{task}: respuesta invalida tras {max_retries + 1} intentos: {last}")
