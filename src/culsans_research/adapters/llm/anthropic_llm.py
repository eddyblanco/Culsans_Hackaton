"""Adaptador StructuredLLMPort sobre la API de Anthropic (SDK opcional: pip install -e .[llm])."""

from __future__ import annotations

import asyncio
import json
import os
import time

from pydantic import BaseModel, ValidationError

from culsans_research.ports.llm import LLMResponse

DEFAULT_MAX_TOKENS = 32000


# Limite de tokens de SALIDA por prompt (en vez de 16000 global): reduce la latencia sin perder calidad. Si una respuesta se
# trunca se reintenta UNA vez con el doble, hasta el tope global (CULSANS_LLM_MAX_TOKENS).
TASK_MAX_TOKENS: dict[str, int] = {
    "scientific_verifier_v1": 3000, "citation_fidelity_v1": 1500, "document_profiler_v1": 2500,
    "claim_extractor_v1": 8000, "verdict_synthesizer_critic_v1": 16000, "query_keywords_v1": 300, "figure_review_v1": 500,
}


def max_tokens_for(task: str, global_cap: int) -> int:
    return min(global_cap, TASK_MAX_TOKENS.get(task, global_cap))


class LLMTruncatedError(RuntimeError):
    pass


def extract_json(text: str) -> str:
    """Tolera bloques ```json ... ``` y texto alrededor: devuelve el objeto JSON mas externo."""
    t = text.strip()
    a, b = t.find("{"), t.rfind("}")
    return t[a : b + 1] if a != -1 and b > a else t


class AnthropicStructuredLLM:
    def __init__(self, api_key: str, model: str, max_retries: int = 2, max_tokens: int | None = None,
                 client=None) -> None:
        if client is None:
            try:
                import anthropic
            except ImportError as e:  # pragma: no cover
                raise RuntimeError("Instale el SDK: pip install -e .[llm]") from e
            client = anthropic.AsyncAnthropic(api_key=api_key)
        self._client = client
        self.model, self.max_retries = model, max_retries
        self.connection_retries, self.connection_backoff = 3, 2.0
        self.max_tokens = max_tokens or int(os.environ.get("CULSANS_LLM_MAX_TOKENS", DEFAULT_MAX_TOKENS))
        # temperature=0 por repetibilidad de los juicios (E1/E2/E3 entre corridas). CULSANS_LLM_TEMPERATURE=none la omite;
        # si el modelo rechaza el parametro, se quita solo y se reintenta (algunos modelos no lo aceptan).
        t = os.environ.get("CULSANS_LLM_TEMPERATURE", "0").strip().lower()
        self.temperature: float | None = None if t in ("none", "") else float(t)

    async def _call_once(self, system: str, msgs: list[dict], max_tokens: int | None = None):
        # streaming: el SDK lo exige para max_tokens altos (peticiones largas)
        kw: dict = {"temperature": self.temperature} if self.temperature is not None else {}
        try:
            async with self._client.messages.stream(
                model=self.model, max_tokens=max_tokens or self.max_tokens, system=system, messages=msgs, **kw
            ) as stream:
                return await stream.get_final_message()
        except Exception as e:
            if kw and type(e).__name__ in ("BadRequestError", "TypeError") \
                    and "temperature" in str(e).lower():
                self.temperature = None  # el modelo no admite el parametro: se omite desde ahora
                return await self._call_once(system, msgs, max_tokens)
            raise

    async def _call(self, system: str, msgs: list[dict], max_tokens: int | None = None):
        """Reintenta con backoff los fallos de conexion/timeout (p. ej. WinError 1236 a mitad del stream)."""
        for attempt in range(self.connection_retries + 1):
            try:
                return await self._call_once(system, msgs, max_tokens)
            except Exception as e:
                transient = type(e).__name__ in ("APIConnectionError", "APITimeoutError", "ConnectError", "ReadTimeout",
                                                 "RemoteProtocolError", "ReadError") or isinstance(e, (ConnectionError, TimeoutError))
                if not transient or attempt >= self.connection_retries:
                    raise
                await asyncio.sleep(self.connection_backoff * (2 ** attempt))

    async def generate(self, *, task: str, system: str, user: str, response_model: type[BaseModel],
                       images: list[bytes] | None = None) -> LLMResponse:
        schema = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
        sys_full = f"{system}" + chr(10)*2 + "Responde SOLO con un objeto JSON valido segun este esquema:" + chr(10) + schema
        content: object = user
        if images:  # imagenes reducidas (JPEG) como bloques base64 + el texto
            import base64

            content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                    "data": base64.b64encode(im).decode()}} for im in images]
            content.append({"type": "text", "text": user})  # type: ignore[union-attr]
        msgs = [{"role": "user", "content": content}]
        tokens, tin, tout, t0, last = 0, 0, 0, time.perf_counter(), None
        limit = max_tokens_for(task, self.max_tokens)
        for _ in range(self.max_retries + 1):
            r = await self._call(sys_full, msgs, limit)
            tin += r.usage.input_tokens
            tout += r.usage.output_tokens
            tokens += r.usage.input_tokens + r.usage.output_tokens
            if getattr(r, "stop_reason", None) == "max_tokens":
                if limit < self.max_tokens:  # tope por prompt insuficiente: se reintenta con el doble (hasta el tope global)
                    limit = min(self.max_tokens, limit * 2)
                    continue
                raise LLMTruncatedError(
                    f"La respuesta de {task} se trunco por max_tokens={self.max_tokens}. Suba CULSANS_LLM_MAX_TOKENS "
                    "o reduzca el tamano de la salida pedida."
                )
            text = extract_json("".join(b.text for b in r.content if getattr(b, "type", "") == "text"))
            try:
                value = response_model.model_validate_json(text)
                return LLMResponse(value=value, tokens=tokens, latency_ms=(time.perf_counter() - t0) * 1000,
                                   input_tokens=tin, output_tokens=tout)
            except ValidationError as e:
                last = e
                msgs = msgs + [
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": f"JSON invalido: {e.errors()[:3]}. Corrige y responde solo JSON."},
                ]
        raise RuntimeError(f"Salida invalida tras reintentos para {task}: {last}")
