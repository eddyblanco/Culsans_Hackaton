from types import SimpleNamespace as NS

import pytest
from pydantic import BaseModel

from culsans_research.adapters.llm.anthropic_llm import (
    AnthropicStructuredLLM,
    LLMTruncatedError,
    extract_json,
)


class Out(BaseModel):
    a: int


class FakeStream:
    def __init__(self, msg): self.msg = msg
    async def __aenter__(self): return self
    async def __aexit__(self, *a): return False
    async def get_final_message(self): return self.msg


class FakeClient:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []
        self.messages = self

    def stream(self, **kw):
        self.calls.append(kw)
        text, stop = self.replies.pop(0)
        return FakeStream(NS(content=[NS(type="text", text=text)], stop_reason=stop,
                             usage=NS(input_tokens=10, output_tokens=5)))


def llm(replies):
    c = FakeClient(replies)
    return AnthropicStructuredLLM("k", "m", client=c), c


async def test_json_in_code_block():
    l, _ = llm([('Aqui:\n```json\n{"a": 3}\n```', "end_turn")])
    r = await l.generate(task="t", system="s", user="u", response_model=Out)
    assert r.value.a == 3 and r.tokens == 15


async def test_truncated_gives_clear_error():
    l, c = llm([('{"a": ', "max_tokens")])
    with pytest.raises(LLMTruncatedError, match="CULSANS_LLM_MAX_TOKENS"):
        await l.generate(task="t", system="s", user="u", response_model=Out)
    assert c.calls[0]["max_tokens"] == 32000


async def test_retry_on_invalid_json_then_ok():
    l, c = llm([("no json", "end_turn"), ('{"a": 1}', "end_turn")])
    assert (await l.generate(task="t", system="s", user="u", response_model=Out)).value.a == 1
    assert len(c.calls) == 2


def test_max_tokens_env(monkeypatch):
    monkeypatch.setenv("CULSANS_LLM_MAX_TOKENS", "2000")
    assert AnthropicStructuredLLM("k", "m", client=object()).max_tokens == 2000


def test_extract_json():
    assert extract_json('x {"a":1} y') == '{"a":1}'


async def test_per_task_token_limits_and_doubling_retry_on_truncation():
    from culsans_research.adapters.llm.anthropic_llm import TASK_MAX_TOKENS, max_tokens_for

    assert TASK_MAX_TOKENS["scientific_verifier_v1"] == 3000 and TASK_MAX_TOKENS["citation_fidelity_v1"] == 1500
    assert max_tokens_for("scientific_verifier_v1", 16000) == 3000 and max_tokens_for("otra_tarea", 16000) == 16000
    assert max_tokens_for("scientific_verifier_v1", 2000) == 2000  # nunca supera el tope global
    m, c = llm([('{"a": 1', "max_tokens"), ('{"a": 1}', "end_turn")])
    m.max_tokens = 16000
    r = await m.generate(task="citation_fidelity_v1", system="s", user="u", response_model=Out)
    assert r.value.a == 1 and [k["max_tokens"] for k in c.calls] == [1500, 3000]  # reintento con el doble
    m2, c2 = llm([('{"a": 1', "max_tokens")])
    m2.max_tokens = 1500  # ya en el tope global: no hay mas margen
    with pytest.raises(LLMTruncatedError):
        await m2.generate(task="citation_fidelity_v1", system="s", user="u", response_model=Out)


async def test_connection_errors_are_retried_with_backoff():
    class APIConnectionError(Exception):
        pass

    m, c = llm([('{"a": 1}', "end_turn")])
    m.connection_backoff = 0
    real = m._call_once
    n = {"c": 0}

    async def flaky(system, msgs, max_tokens=None):
        n["c"] += 1
        if n["c"] < 3:
            raise APIConnectionError("WinError 1236")
        return await real(system, msgs, max_tokens)

    m._call_once = flaky
    r = await m.generate(task="t", system="s", user="u", response_model=Out)
    assert r.value.a == 1 and n["c"] == 3

    async def always(system, msgs, max_tokens=None):
        raise APIConnectionError("down")

    m._call_once = always
    with pytest.raises(APIConnectionError):
        await m.generate(task="t", system="s", user="u", response_model=Out)

    async def not_transient(system, msgs, max_tokens=None):
        raise ValueError("bug")

    m._call_once = not_transient
    with pytest.raises(ValueError):
        await m.generate(task="t", system="s", user="u", response_model=Out)


async def test_temperature_zero_by_default_and_dropped_if_model_rejects_it():
    class BadRequestError(Exception):
        pass

    class RejectingClient(FakeClient):
        def stream(self, **kw):
            if "temperature" in kw:
                self.calls.append(kw)
                raise BadRequestError("temperature is not supported for this model")
            return super().stream(**kw)

    c = RejectingClient([('{"a": 2}', "end_turn")])
    l = AnthropicStructuredLLM("k", "m", client=c)
    assert l.temperature == 0.0
    assert (await l.generate(task="t", system="s", user="u", response_model=Out)).value.a == 2
    assert c.calls[0]["temperature"] == 0.0 and "temperature" not in c.calls[1] and l.temperature is None


def test_temperature_env_none(monkeypatch):
    monkeypatch.setenv("CULSANS_LLM_TEMPERATURE", "none")
    assert AnthropicStructuredLLM("k", "m", client=object()).temperature is None


async def test_temperature_dropped_when_sdk_rejects_the_keyword():
    class TypeErrorClient(FakeClient):
        def stream(self, **kw):
            if "temperature" in kw:
                self.calls.append(kw)
                raise TypeError("AsyncMessages.stream() got an unexpected keyword argument 'temperature'")
            return super().stream(**kw)

    c = TypeErrorClient([('{"a": 5}', "end_turn")])
    l = AnthropicStructuredLLM("k", "m", client=c)
    assert (await l.generate(task="t", system="s", user="u", response_model=Out)).value.a == 5
    assert l.temperature is None and "temperature" not in c.calls[1]
