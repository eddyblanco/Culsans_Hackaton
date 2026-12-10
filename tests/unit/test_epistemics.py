import math

from hypothesis import given
from hypothesis import strategies as st

from culsans_research.math_core.epistemics import (
    Mass,
    combine,
    combine_all,
    combine_dempster,
    combine_yager,
    discounted_mass,
    shannon_entropy,
    status_from_mass,
)

unit = st.floats(0, 1, allow_nan=False)


@st.composite
def masses(draw):
    a, b = draw(unit), draw(unit)
    s, c = min(a, b), 1 - max(a, b)
    return Mass(s, c, max(0.0, 1 - s - c))


@given(masses(), masses())
def test_mass_conservation(m1, m2):
    m, k, _ = combine(m1, m2)
    assert abs(m.s + m.c + m.omega - 1.0) < 1e-9
    assert 0 <= k <= 1 + 1e-9
    if k < 0.999:
        m, _ = combine_dempster(m1, m2)
        assert abs(m.s + m.c + m.omega - 1.0) < 1e-9
    m, _ = combine_yager(m1, m2)
    assert abs(m.s + m.c + m.omega - 1.0) < 1e-9


@given(masses())
def test_zero_credibility_source_is_neutral_element(m1):
    ignorance = discounted_mass(0.5, 0.3, 0.2, weight=0.0)
    assert ignorance == Mass(0.0, 0.0, 1.0)
    m, k = combine_dempster(m1, ignorance)
    assert k == 0
    assert (m.s, m.c, m.omega) == (m1.s, m1.c, m1.omega) or all(
        abs(x - y) < 1e-12 for x, y in zip((m.s, m.c, m.omega), (m1.s, m1.c, m1.omega)))


def test_shafer_discount_keeps_ignorance_for_tangential_sources():
    m = discounted_mass(0.6, 0.2, 0.2, weight=0.5)
    assert math.isclose(m.s, 0.3) and math.isclose(m.c, 0.1) and math.isclose(m.omega, 0.6)


def test_extreme_conflict_switches_to_yager_and_keeps_uncertainty():
    a, b = Mass(0.9, 0.0, 0.1), Mass(0.0, 0.9, 0.1)
    m, k, rule = combine(a, b)
    assert rule == "yager" and k > 0.7
    assert m.omega > 0.8 and m.s < 0.1 and m.c < 0.1  # no colapsa a falsa confianza
    total, kmax, extreme = combine_all([a, b])
    assert extreme and total.omega > 0.8


def test_split_literature_preserves_uncertainty_over_03():
    ev = [discounted_mass(0.8, 0.1, 0.1, 0.5), discounted_mass(0.1, 0.8, 0.1, 0.5)]
    m, _, _ = combine_all(ev)
    assert m.omega > 0.3


def test_entropy_extremes():
    assert shannon_entropy([1, 0, 0, 0]) == 0.0
    assert math.isclose(shannon_entropy([0.25] * 4), 2.0)
    assert shannon_entropy([0, 0, 0, 0]) == 0.0


@given(st.lists(unit, min_size=4, max_size=4))
def test_entropy_bounds(p):
    assert -1e-9 <= shannon_entropy(p) <= 2.0 + 1e-9


def test_no_parallel_bayesian_engine():
    import culsans_research.math_core.epistemics as ep

    assert not any(hasattr(ep, n) for n in ("bayes_update", "log_likelihood_ratio", "logit", "sigmoid"))


def test_status_partition_boundaries_in_strict_order():
    M = Mass
    assert status_from_mass(M(0.0, 0.0, 1.0), has_evidence=False) == "unverified"
    # (2) omega > 0.55 manda sobre todo lo demas
    assert status_from_mass(M(0.0, 0.44, 0.56)) == "insufficient_evidence"
    assert status_from_mass(M(0.45, 0.0, 0.55)) != "insufficient_evidence"  # frontera: omega == 0.55 no es insuficiente
    # (3) contradicted: m(C)>=0.45 y margen >= 0.15
    assert status_from_mass(M(0.0, 0.45, 0.55)) == "contradicted"  # omega==0.55 ya no es insuficiente
    assert status_from_mass(M(0.0, 0.449, 0.551)) == "insufficient_evidence"
    assert status_from_mass(M(0.20, 0.40, 0.40)) == "partially_supported"  # m(C)<0.45
    assert status_from_mass(M(0.10, 0.45, 0.45)) == "contradicted"
    assert status_from_mass(M(0.32, 0.46, 0.22)) == "partially_supported"  # margen 0.14
    assert status_from_mass(M(0.25, 0.45, 0.30)) == "contradicted"  # margen 0.20
    assert status_from_mass(M(0.5, 0.5, 0.0)) == "partially_supported"  # sin margen
    # (4) supported: m(S)>=0.60 y m(C)<0.15
    assert status_from_mass(M(0.60, 0.14, 0.26)) == "supported"
    assert status_from_mass(M(0.60, 0.15, 0.25)) == "partially_supported"
    assert status_from_mass(M(0.59, 0.0, 0.41)) == "partially_supported"
