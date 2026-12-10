"""v3.1 A1: ignorancia pura, un solo motor epistemico, libro mayor por fuente independiente."""

import pytest

from culsans_research.agents.ledger import DocMass, collapse_by_document, ledger_mass, merge_into_ledger
from culsans_research.domain import llm_outputs
from culsans_research.domain.enums import CITATION_AUDIT_THRESHOLD, CRITICAL_CLAIM_THRESHOLD
from culsans_research.domain.schemas import ExtractedClaim, MassTriplet, StrictModel
from culsans_research.math_core.epistemics import Mass, discounted_mass

FORBIDDEN = {"posterior_confidence", "confidence", "overall_confidence", "current_confidence"}


def _llm_models():
    return [m for m in vars(llm_outputs).values()
            if isinstance(m, type) and issubclass(m, StrictModel) and m.__module__ == llm_outputs.__name__]


def test_no_llm_output_schema_emits_confidence_fields():
    models = _llm_models()
    assert len(models) >= 8
    for m in models:
        assert not (FORBIDDEN & set(m.model_fields)), m.__name__


def test_constants():
    assert CRITICAL_CLAIM_THRESHOLD == 0.75 and CITATION_AUDIT_THRESHOLD == 0.65


def test_claim_starts_in_pure_ignorance():
    c = ExtractedClaim(document_id="d", run_id="r", statement="x", claim_type="finding",
                       supporting_segment_ids=["s"], criticality=0.5, created_by_event_id="e")
    assert c.current_confidence == 0.0 and c.verification_status == "unverified"
    assert c.evidence_ledger_by_source == {} and c.evaluated_with_evidence_steps == 0
    m, k, _ = ledger_mass(c.evidence_ledger_by_source)
    assert (m.s, m.c, m.omega) == (0.0, 0.0, 1.0) and k == 0.0


def test_masstriplet_must_sum_to_one():
    with pytest.raises(ValueError):
        MassTriplet(s=0.5, c=0.5, omega=0.5)


def dm(key, ps, pc, w, quality=1):
    return DocMass(key, discounted_mass(ps, pc, 1 - ps - pc, w), w, w * (ps + pc), quality)


def test_independence_one_mass_per_document_best_strength():
    # tres pasajes del MISMO paper no triplican la evidencia: se conserva el de mayor w*(pS+pC)
    items = [dm("doi:a", 0.8, 0.0, 0.5), dm("doi:a", 0.9, 0.0, 0.7), dm("doi:a", 0.7, 0.0, 0.4)]
    out = collapse_by_document(items)
    assert list(out) == ["doi:a"] and out["doi:a"].mass.s == pytest.approx(0.7 * 0.9)


def test_internal_clash_is_weighted_average():
    items = [dm("internal_document", 0.9, 0.0, 0.6), dm("internal_document", 0.0, 0.9, 0.6)]
    plain = collapse_by_document(items)["internal_document"].mass
    avg = collapse_by_document(items, average_on_clash=True)["internal_document"].mass
    assert plain.s != avg.s or plain.c != avg.c
    assert avg.s == pytest.approx(avg.c)


def test_ledger_adds_independent_sources_and_replaces_improved_version():
    ledger: dict[str, MassTriplet] = {}
    merge_into_ledger(ledger, {"doi:a": dm("doi:a", 0.8, 0.0, 0.3, quality=0)})
    merge_into_ledger(ledger, {"doi:b": dm("doi:b", 0.8, 0.0, 0.3)})
    assert set(ledger) == {"doi:a", "doi:b"}
    only_a = ledger["doi:a"].s
    # texto completo tras el abstract REEMPLAZA la entrada (aunque sea menos favorable)
    merge_into_ledger(ledger, {"doi:a": dm("doi:a", 0.1, 0.0, 0.3, quality=1)})
    assert ledger["doi:a"].quality == 1 and ledger["doi:a"].s < only_a and len(ledger) == 2
    # una version de igual calidad pero menos informativa no pisa a la previa
    before = ledger["doi:b"].s
    merge_into_ledger(ledger, {"doi:b": dm("doi:b", 0.2, 0.0, 0.3)})
    assert ledger["doi:b"].s == before
    m, _, _ = ledger_mass(ledger)
    assert m.s > ledger["doi:b"].s  # combinacion asociativa de las entradas unicas


def test_ledger_mass_is_order_independent():
    a = {"x": MassTriplet(s=0.3, c=0.1, omega=0.6), "y": MassTriplet(s=0.2, c=0.2, omega=0.6)}
    b = dict(reversed(list(a.items())))
    ma, _, _ = ledger_mass(a)
    mb, _, _ = ledger_mass(b)
    assert (ma.s, ma.c) == pytest.approx((mb.s, mb.c))
    assert isinstance(ma, Mass)


# ---------------------------------------------------------------- v3.1.2: descuento de la masa interna
def test_internal_discount_applies_only_to_literature_style_claims():
    from culsans_research.agents.ledger import INTERNAL_DISCOUNT, internal_discount_for

    assert internal_discount_for({"literature_validation"}) == INTERNAL_DISCOUNT == 0.7
    assert internal_discount_for({"conceptual", "internal_consistency"}) == 0.7
    for k in ("internal_consistency", "data_check", "method_rigor", "citation_verification"):
        assert internal_discount_for({k}) == 1.0  # sin descuento en consistencia/datos/metodo puramente internos
    assert internal_discount_for(set()) == 1.0


def test_discounted_ledger_still_sums_to_one_and_moves_mass_to_omega():
    from culsans_research.agents.ledger import INTERNAL_KEY

    led = {INTERNAL_KEY: MassTriplet(s=0.62, c=0.0, omega=0.38), "doi:x": MassTriplet(s=0.2, c=0.0, omega=0.8)}
    plain, _, _ = ledger_mass(led)
    disc, _, _ = ledger_mass(led, 0.5)
    assert abs(disc.s + disc.c + disc.omega - 1.0) < 1e-9 and disc.omega > plain.omega and disc.s < plain.s


def test_discount_requires_external_evidence_and_strong_external_can_decide():
    from culsans_research.agents.ledger import INTERNAL_KEY
    from culsans_research.math_core.epistemics import status_from_mass

    internal_only = {INTERNAL_KEY: MassTriplet(s=0.66, c=0.0, omega=0.34)}
    # sin fuente externa evaluada NO hay descuento (la prueba interna es la unica disponible)
    assert ledger_mass(internal_only, 0.5)[0] == ledger_mass(internal_only)[0]
    # con una fuente externa significativa pero debil, el interno se descuenta y deja de dominar
    weak_ext = {INTERNAL_KEY: MassTriplet(s=0.66, c=0.0, omega=0.34), "doi:ext": MassTriplet(s=0.15, c=0.0, omega=0.85)}
    plain, _, _ = ledger_mass(weak_ext)
    disc, _, _ = ledger_mass(weak_ext, 0.5)
    assert status_from_mass(plain) == "supported" and status_from_mass(disc) != "supported"
    strong = {INTERNAL_KEY: MassTriplet(s=0.3, c=0.0, omega=0.7), "doi:ext": MassTriplet(s=0.8, c=0.0, omega=0.2)}
    assert status_from_mass(ledger_mass(strong, 0.5)[0]) == "supported"  # la evidencia externa fuerte si lleva a supported
    contra = {INTERNAL_KEY: MassTriplet(s=0.3, c=0.0, omega=0.7), "doi:ext": MassTriplet(s=0.0, c=0.8, omega=0.2)}
    assert status_from_mass(ledger_mass(contra, 0.5)[0]) == "contradicted"
    # frontera de significancia: 0.149 no activa el descuento, 0.15 si; la masa sigue sumando 1
    for ext_s, active in ((0.149, False), (0.15, True)):
        led = {INTERNAL_KEY: MassTriplet(s=0.6, c=0.0, omega=0.4), "doi:ext": MassTriplet(s=ext_s, c=0.0, omega=1 - ext_s)}
        m, _, _ = ledger_mass(led, 0.5)
        assert abs(m.s + m.c + m.omega - 1.0) < 1e-9
        assert (m != ledger_mass(led)[0]) is active, ext_s
    # la significancia usa la masa externa COMBINADA: dos fuentes debiles independientes pueden activarla
    two = {INTERNAL_KEY: MassTriplet(s=0.6, c=0.0, omega=0.4), "doi:a": MassTriplet(s=0.1, c=0.0, omega=0.9),
           "doi:b": MassTriplet(s=0.1, c=0.0, omega=0.9)}  # combinado: 0.19
    assert ledger_mass(two, 0.5)[0] != ledger_mass(two)[0]
    # una entrada externa vacia (m(S)+m(C)=0) no cuenta como evaluada
    empty_ext = {INTERNAL_KEY: MassTriplet(s=0.6, c=0.0, omega=0.4), "doi:ext": MassTriplet(s=0.0, c=0.0, omega=1.0)}
    assert ledger_mass(empty_ext, 0.5)[0] == ledger_mass(empty_ext)[0]


from hypothesis import given
from hypothesis import strategies as st


@given(st.floats(0, 1), st.floats(0, 1), st.floats(0, 1), st.floats(0, 1), st.floats(0.0, 1.0))
def test_property_discounted_combination_is_a_valid_mass(a, b, c, d, f):
    from culsans_research.agents.ledger import INTERNAL_KEY

    def trip(x, y):
        s, cc = min(x, y), 1 - max(x, y)
        return MassTriplet(s=s, c=cc, omega=max(0.0, 1 - s - cc))

    led = {INTERNAL_KEY: trip(a, b), "doi:e": trip(c, d)}
    m, _, _ = ledger_mass(led, f)
    assert abs(m.s + m.c + m.omega - 1.0) < 1e-6 and m.s >= -1e-9 and m.c >= -1e-9 and m.omega >= -1e-9
