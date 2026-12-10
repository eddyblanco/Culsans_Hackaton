from culsans_research.math_core.stopping import (
    ClaimSnapshot,
    critical_coverage_met,
    evaluate_stop,
    novelty_decay_index,
    novelty_decay_triggered,
)

SEQ = [0.8, 0.5, 0.09, 0.08, 0.15, 0.07, 0.06, 0.05]


def test_novelty_decay_does_not_fire_at_index_3_but_at_7():
    assert novelty_decay_index(SEQ[:4], epsilon=0.10, k=3) is None  # solo 2 rondas bajas
    assert novelty_decay_index(SEQ[:5], epsilon=0.10, k=3) is None  # repunte a 0.15
    assert novelty_decay_index(SEQ, epsilon=0.10, k=3) == 7
    assert novelty_decay_triggered(SEQ, 0.10, 3)
    assert not novelty_decay_triggered(SEQ[:6], 0.10, 3)


def base(**kw):
    d = dict(step=1, max_steps=10, tokens_used=0, max_tokens=1000, elapsed_sec=0, max_time_sec=60,
             claims=[], round_novelty=[])
    d.update(kw)
    return evaluate_stop(**d)


def test_criteria_order_budget_before_coverage_before_novelty():
    ok_claim = [ClaimSnapshot(0.9, "supported", 0.95)]
    r = base(step=10, claims=ok_claim, round_novelty=[0.01] * 3)
    assert r.stop and r.reason == "hard_budget"
    r = base(claims=ok_claim, round_novelty=[0.01] * 3)
    assert r.reason == "critical_coverage"
    r = base(claims=[ClaimSnapshot(0.9, "unverified", 0.5)], round_novelty=[0.01] * 3)
    assert r.reason == "novelty_decay"
    assert not base(claims=[ClaimSnapshot(0.9, "unverified", 0.5)], round_novelty=[0.5]).stop
    assert base(tokens_used=1000).reason == "hard_budget"
    assert base(elapsed_sec=60).reason == "hard_budget"


def test_coverage_rules():
    low = ClaimSnapshot(0.5, "unverified", 0.5)  # no critica: no cuenta
    assert critical_coverage_met([low])
    assert not critical_coverage_met([ClaimSnapshot(0.8, "supported", 0.79)])
    assert critical_coverage_met([ClaimSnapshot(0.8, "supported", 0.80)])
    assert critical_coverage_met([ClaimSnapshot(0.9, "contradicted", 0.1, True)])
    assert not critical_coverage_met([ClaimSnapshot(0.9, "contradicted", 0.1, False)])


def test_novelty_decay_blocked_until_critical_pass_complete():
    low = [0.01] * 3
    open_claim = [ClaimSnapshot(0.9, "unverified", 0.0)]
    assert not base(claims=open_claim, round_novelty=low, critical_pass_complete=False).stop
    assert base(claims=open_claim, round_novelty=low, critical_pass_complete=True).reason == "novelty_decay"
    # el presupuesto duro SIEMPRE detiene
    assert base(step=10, claims=open_claim, round_novelty=low, critical_pass_complete=False).reason == "hard_budget"


def test_cost_ceiling_keeps_20_percent_reserve_for_closing():
    assert not base(cost_usd=1.19, max_cost_usd=1.50).stop
    r = base(cost_usd=1.2001, max_cost_usd=1.50)
    assert r.stop and r.reason == "hard_budget" and "reserva" in r.detail
