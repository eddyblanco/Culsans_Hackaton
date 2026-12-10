"""TraceRecorder: grafo causal (DAG) de TraceEvent con propagacion por contextvars."""

from __future__ import annotations

import functools
import hashlib
import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from culsans_research.domain.enums import AgentName, TraceAction
from culsans_research.domain.schemas import TraceEvent, new_id
from culsans_research.tracing import context as ctx


def hash_payload(payload: Any) -> str:
    """SHA-256 estable de un payload JSON-serializable (auditoria sin duplicar texto)."""
    raw = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class Span:
    """Subetapa en curso. ``event_id`` esta disponible desde la entrada para sellar ``created_by_event_id``."""

    def __init__(self, event_id: str, caused_by: str | None) -> None:
        self.event_id = event_id
        self.caused_by_event_id = caused_by
        self.input_refs: list[str] = []
        self.output_refs: list[str] = []
        self.summary = ""
        self.metrics: dict[str, float] = {}
        self.status: str = "ok"
        self.payload: Any = None

    def set_inputs(self, *refs: str) -> None:
        self.input_refs.extend(refs)

    def set_outputs(self, *refs: str) -> None:
        self.output_refs.extend(refs)

    def summarize(self, text: str) -> None:
        self.summary = text

    def metric(self, name: str, value: float) -> None:
        self.metrics[name] = float(value)

    def warn(self) -> None:
        self.status = "warning"


class TraceRecorder:
    def __init__(self, run_id: str, sink: Callable[[TraceEvent], None] | None = None) -> None:
        self.run_id = run_id
        self.events: list[TraceEvent] = []
        self._sink = sink
        ctx.current_run_id.set(run_id)
        ctx.last_event_id.set(None)

    @property
    def last_event_id(self) -> str | None:
        return ctx.last_event_id.get()

    def set_cursor(self, event_id: str | None) -> None:
        """Handoff inter-agente: fija explicitamente el padre del siguiente evento."""
        ctx.last_event_id.set(event_id)

    @contextmanager
    def span(
        self,
        agent: AgentName,
        substage: str,
        action: TraceAction,
        *,
        step: int | None = None,
        caused_by: str | None = None,
        inputs: list[str] | None = None,
    ) -> Iterator[Span]:
        parent = caused_by if caused_by is not None else ctx.last_event_id.get()
        sp = Span(new_id("evt"), parent)
        if inputs:
            sp.set_inputs(*inputs)
        try:
            yield sp
        except Exception as exc:
            sp.status = "error"
            sp.summary = sp.summary or f"{type(exc).__name__}: {exc}"
            self._emit(agent, substage, action, sp, step)
            raise
        self._emit(agent, substage, action, sp, step)

    def _emit(self, agent: AgentName, substage: str, action: TraceAction, sp: Span, step: int | None) -> None:
        event = TraceEvent(
            event_id=sp.event_id,
            run_id=self.run_id,
            step=ctx.current_step.get() if step is None else step,
            agent=agent,
            substage=substage,
            action=action,
            caused_by_event_id=sp.caused_by_event_id,
            input_refs=sp.input_refs,
            output_refs=sp.output_refs,
            data_flow_summary=sp.summary or substage,
            payload_hash=hash_payload(sp.payload) if sp.payload is not None else None,
            metrics=sp.metrics,
            status=sp.status,  # type: ignore[arg-type]
        )
        self.events.append(event)
        ctx.last_event_id.set(event.event_id)
        if self._sink is not None:
            self._sink(event)


def trace_substage(agent: AgentName, substage: str, action: TraceAction):
    """Decorador para metodos (sync o async) de una clase con atributo ``tracer``."""

    def deco(fn):
        import inspect

        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def awrapper(self, *a, **kw):
                with self.tracer.span(agent, substage, action) as sp:
                    kw_span = {"span": sp} if "span" in inspect.signature(fn).parameters else {}
                    return await fn(self, *a, **kw, **kw_span)

            return awrapper

        @functools.wraps(fn)
        def wrapper(self, *a, **kw):
            with self.tracer.span(agent, substage, action) as sp:
                kw_span = {"span": sp} if "span" in inspect.signature(fn).parameters else {}
                return fn(self, *a, **kw, **kw_span)

        return wrapper

    return deco
