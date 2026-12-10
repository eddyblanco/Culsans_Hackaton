"""Contabilidad de costo y tiempo por tarea, sin llamadas ni esperas extra.

Cada respuesta del LLM ya trae tokens y latencia; ``UsageTracker.record`` solo los acumula en memoria al terminar la
llamada. ``summarize`` los une con ``pricing.yaml`` y con los eventos ``step_timing`` del trace."""

from __future__ import annotations

from dataclasses import dataclass, field

from culsans_research.pricing import cost_usd


@dataclass
class TaskUsage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0


@dataclass
class UsageTracker:
    by_task: dict[str, TaskUsage] = field(default_factory=dict)

    def record(self, task: str, response) -> None:
        u = self.by_task.setdefault(task, TaskUsage())
        u.calls += 1
        out = getattr(response, "output_tokens", 0) or 0
        inp = getattr(response, "input_tokens", 0) or (0 if out else getattr(response, "tokens", 0))
        u.input_tokens += inp
        u.output_tokens += out
        u.latency_ms += getattr(response, "latency_ms", 0.0) or 0.0

    def summarize(self, model: str, step_events=()) -> dict:
        tasks = {}
        for name, u in sorted(self.by_task.items()):
            tasks[name] = {
                "calls": u.calls, "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
                "llm_seconds": round(u.latency_ms / 1000.0, 2),
                "cost_usd": round(cost_usd(model, u.input_tokens, u.output_tokens), 5),
            }
        steps = [{"step": e.step, "seconds": round(e.metrics.get("step_seconds", 0.0), 2),
                  "tokens": int(e.metrics.get("step_tokens", 0)), "detail": e.data_flow_summary}
                 for e in step_events if e.substage == "step_timing"]
        return {
            "model": model,
            "total_calls": sum(t["calls"] for t in tasks.values()),
            "total_input_tokens": sum(t["input_tokens"] for t in tasks.values()),
            "total_output_tokens": sum(t["output_tokens"] for t in tasks.values()),
            "total_cost_usd": round(sum(t["cost_usd"] for t in tasks.values()), 5),
            "by_task": tasks, "steps": steps,
        }
