"""contextvars para propagar run_id, step y el ultimo evento (caused_by_event_id)."""

from contextvars import ContextVar

current_run_id: ContextVar[str | None] = ContextVar("culsans_run_id", default=None)
current_step: ContextVar[int] = ContextVar("culsans_step", default=0)
last_event_id: ContextVar[str | None] = ContextVar("culsans_last_event_id", default=None)
