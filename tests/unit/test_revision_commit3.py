import itertools

import pytest

from culsans_research.agents.verifier_synthesizer import SCOPE_WEIGHT
from culsans_research.math_core.epistemics import Mass, combine_all, combine_dempster, status_from_mass


def _m(s, c):
    return Mass(s, c, 1.0 - s - c)


def test_combine_all_is_order_independent_even_across_the_yager_threshold():
    ms = [_m(0.7, 0.0), _m(0.0, 0.6), _m(0.5, 0.1), _m(0.0, 0.5)]
    ref = combine_all(ms)
    for perm in itertools.permutations(ms):
        got = combine_all(perm)
        assert got[0].s == pytest.approx(ref[0].s) and got[0].c == pytest.approx(ref[0].c)
        assert got[1] == pytest.approx(ref[1]) and got[2] == ref[2]


def test_combine_all_equals_sequential_dempster_when_conflict_is_moderate():
    a, b, c = _m(0.6, 0.1), _m(0.5, 0.0), _m(0.3, 0.1)
    seq, _ = combine_dempster(combine_dempster(a, b)[0], c)
    got, k, extreme = combine_all([a, b, c])
    assert got.s == pytest.approx(seq.s) and got.c == pytest.approx(seq.c) and not extreme and k < 0.7


def test_combine_all_total_conflict_goes_to_omega_and_empty_is_vacuous():
    got, k, extreme = combine_all([_m(1.0, 0.0), _m(0.0, 1.0)])
    assert extreme and k == pytest.approx(1.0) and got.omega == pytest.approx(1.0)
    assert combine_all([])[0] == Mass.vacuous()


def test_extreme_conflict_cannot_yield_supported():
    m = _m(0.7, 0.05)
    assert status_from_mass(m) == "supported"
    assert status_from_mass(m, True, extreme_conflict=True) == "partially_supported"


def test_scope_weights_discount_support_too():
    assert SCOPE_WEIGHT == {"full": 1.0, "partial": 0.5, "mismatch": 0.0}
