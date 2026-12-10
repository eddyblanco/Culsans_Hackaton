import math

from culsans_research.math_core.prioritization import (
    PriorityWeights,
    low_gain_retries,
    mean_novelty,
    priority_score,
)


def test_first_attempt_uses_full_novelty():
    assert mean_novelty([], 0) == 1.0
    w = PriorityWeights()
    p = priority_score([0.9, 0.4], 0.0, [], 0, w)
    assert math.isclose(p, w.w_crit * 0.9 + w.w_uncertainty * 1.0 + w.w_novelty * 1.0)


def test_dead_ends_are_penalized_exponentially():
    w = PriorityWeights()
    fresh = priority_score([0.9], 0.2, [0.5], 1, w)
    stale = priority_score([0.9], 0.2, [0.05, 0.05], 2, w)
    assert stale < fresh * math.exp(-w.eta) + 1e-9
    assert low_gain_retries([0.05, 0.5, 0.01], w.tau_min) == 2


def test_priority_is_bounded_and_monotone_in_confidence():
    w = PriorityWeights()
    lo = priority_score([1.0], 0.0, [], 0, w)
    hi = priority_score([1.0], 1.0, [], 0, w)
    assert 0 <= hi < lo <= 1
