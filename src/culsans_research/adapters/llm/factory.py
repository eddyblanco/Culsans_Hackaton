from __future__ import annotations

from culsans_research.config import LLMConfig


def build_llm(cfg: LLMConfig, mock_handlers=None):
    if cfg.provider == "anthropic":
        from culsans_research.adapters.llm.anthropic_llm import AnthropicStructuredLLM

        return AnthropicStructuredLLM(cfg.require_key(), cfg.model_name)
    if cfg.provider in ("openai", "ollama", "local", "openai-compatible"):
        from culsans_research.adapters.llm.openai_compat import OpenAICompatibleLLM

        base = cfg.base_url or ("http://localhost:11434/v1" if cfg.provider == "ollama" else "https://api.openai.com/v1")
        key = cfg.require_key() if not cfg.is_local else cfg.api_key.get_secret_value()
        return OpenAICompatibleLLM(base, cfg.model_name, key)
    if cfg.provider == "mock":
        from culsans_research.adapters.llm.mock import DeterministicMockLLM

        return DeterministicMockLLM(mock_handlers or {})
    raise NotImplementedError(f"Proveedor '{cfg.provider}' aun no implementado (disponibles: anthropic, openai/ollama/local, mock).")
