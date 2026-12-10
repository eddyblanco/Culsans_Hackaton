"""Costeo de llamadas LLM desde ``pricing.yaml`` (unica fuente de precios)."""

from __future__ import annotations

from functools import cache
from importlib import resources

import yaml


@cache
def _table() -> dict:
    return yaml.safe_load(resources.files("culsans_research").joinpath("pricing.yaml").read_text(encoding="utf-8"))


def price_for(model: str) -> tuple[float, float]:
    t = _table()
    name = model.lower()
    for key, p in t.get("models", {}).items():
        if key in name:
            return float(p["input"]), float(p["output"])
    d = t["default"]
    return float(d["input"]), float(d["output"])


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    pin, pout = price_for(model)
    return (input_tokens * pin + output_tokens * pout) / 1_000_000.0
