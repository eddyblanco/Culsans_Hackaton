import pytest

from culsans_research.domain.schemas import TraceEvent
from culsans_research.tracing import TraceIntegrityError, TraceRecorder, event_precedes, validate_trace_dag


def make_chain():
    tr = TraceRecorder("run1")
    with tr.span("ingestion", "hash_input", "read") as a:
        pass
    with tr.span("planner_router", "route", "route") as b:
        b.set_inputs(a.event_id)
    with tr.span("retriever_ranker", "rrf_fusion", "transform") as c:
        c.metric("k", 60)
        c.payload = {"x": 1}
    return tr, a, b, c


def test_spans_chain_causally():
    tr, a, b, c = make_chain()
    assert [e.caused_by_event_id for e in tr.events] == [None, a.event_id, b.event_id]
    assert tr.events[2].payload_hash and len(tr.events[2].payload_hash) == 64
    validate_trace_dag(tr.events)
    assert event_precedes(tr.events, a.event_id, c.event_id)
    assert not event_precedes(tr.events, c.event_id, a.event_id)


def test_error_in_span_is_recorded_and_reraised():
    tr = TraceRecorder("run1")
    with tr.span("ingestion", "x", "read"):
        pass
    with pytest.raises(RuntimeError), tr.span("planner_router", "boom", "route"):
        raise RuntimeError("fallo")
    assert tr.events[-1].status == "error"


def test_explicit_cursor_for_agent_handoff():
    tr = TraceRecorder("r")
    with tr.span("ingestion", "root", "read") as root:
        pass
    with tr.span("planner_router", "x", "route"):
        pass
    tr.set_cursor(root.event_id)
    with tr.span("retriever_ranker", "y", "retrieve", caused_by=None):
        pass
    assert tr.events[-1].caused_by_event_id == root.event_id


def _ev(i, parent, agent="planner_router"):
    return TraceEvent(event_id=i, run_id="r", step=0, agent=agent, substage="s", action="read",
                      caused_by_event_id=parent, data_flow_summary="x")


def test_dag_validation_failures():
    with pytest.raises(TraceIntegrityError):  # dos raices
        validate_trace_dag([_ev("a", None, "ingestion"), _ev("b", None)])
    with pytest.raises(TraceIntegrityError):  # padre inexistente
        validate_trace_dag([_ev("a", None, "ingestion"), _ev("b", "zzz")])
    with pytest.raises(TraceIntegrityError):  # raiz no es ingestion
        validate_trace_dag([_ev("a", None, "planner_router")])
    with pytest.raises(TraceIntegrityError):  # ciclo aislado (a es raiz; b<->c)
        validate_trace_dag([_ev("a", None, "ingestion"), _ev("b", "c"), _ev("c", "b")])
