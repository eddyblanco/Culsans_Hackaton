"""StructuredLLMPort sobre un endpoint compatible con OpenAI (/chat/completions): OpenAI, Ollama, vLLM, LM Studio.

Sirve para el modelo LOCAL (CULSANS_LLM_BASE_URL=http://localhost:11434/v1): ningun segmento sale de la maquina."""

from __future__ import annotations

import json
import time

import httpx
from pydantic import BaseModel, ValidationError

from culsans_research.adapters.llm.anthropic_llm import LLMTruncatedError, extract_json
from culsans_research.ports.llm import LLMResponse


class OpenAICompatibleLLM:
    def __init__(self, base_url: str, model: str, api_key: str = "", max_retries: int = 2, max_tokens: int = 8000,
                 client: httpx.AsyncClient | None = None, timeout: float = 300.0) -> None:
        self.base_url, self.model, self.max_retries, self.max_tokens = base_url.rstrip("/"), model, max_retries, max_tokens
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client or httpx.AsyncClient(headers=headers, timeout=timeout)

    async def _call(self, system: str, msgs: list[dict]) -> dict:
        body = {"model": self.model, "max_tokens": self.max_tokens, "temperature": 0,
                "messages": [{"role": "system", "content": system}, *msgs]}
        r = await self._client.post(f"{self.base_url}/chat/completions", json=body)
        r.raise_for_status()
        return r.json()

    async def generate(self, *, task: str, system: str, user: str, response_model: type[BaseModel],
                       images: list[bytes] | None = None) -> LLMResponse:
        schema = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
        sys_full = f"{system}\n\nResponde SOLO con un objeto JSON valido segun este esquema:\n{schema}"
        content: object = user
        if images:
            import base64

            content = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(im).decode()}}
                       for im in images] + [{"type": "text", "text": user}]
        msgs = [{"role": "user", "content": content}]
        tin = tout = 0
        t0, last = time.perf_counter(), None
        for _ in range(self.max_retries + 1):
            data = await self._call(sys_full, msgs)
            usage = data.get("usage") or {}
            tin += int(usage.get("prompt_tokens", 0))
            tout += int(usage.get("completion_tokens", 0))
            choice = (data.get("choices") or [{}])[0]
            if choice.get("finish_reason") == "length":
                raise LLMTruncatedError(f"La respuesta de {task} se trunco por max_tokens={self.max_tokens}.")
            text = extract_json((choice.get("message") or {}).get("content") or "")
            try:
                value = response_model.model_validate_json(text)
                return LLMResponse(value=value, tokens=tin + tout, latency_ms=(time.perf_counter() - t0) * 1000,
                                   input_tokens=tin, output_tokens=tout)
            except ValidationError as e:
                last = e
                msgs = msgs + [{"role": "assistant", "content": text},
                               {"role": "user", "content": f"JSON invalido: {e.errors()[:3]}. Corrige y responde solo JSON."}]
        raise RuntimeError(f"Salida invalida tras reintentos para {task}: {last}")
