"""v3.1 A7: golden suite inicial contra el LLM simulado (CI). La corrida con LLM real va marcada ``real_llm``."""

import json

import pytest

from culsans_research.evaluation.golden import GoldenError, perturb_document
from culsans_research.evaluation.metrics import (
    THRESHOLDS,
    GoldenReport,
    evaluate_golden,
    expected_calibration_error,
)
from tests.evaluation.mock_detector import FIXTURE, make_engine

CLEAN = FIXTURE.read_text(encoding="utf-8")


def test_perturbation_is_reproducible_and_seeds_three_known_errors():
    a, ma = perturb_document(CLEAN, name="clean_paper.md")
    b, mb = perturb_document(CLEAN, name="clean_paper.md")
    assert a == b and ma == mb  # sin azar: mismas entradas -> mismas salidas
    kinds = {e["kind"]: e for e in ma["errors"]}
    assert set(kinds) == {"numeric_mismatch", "retracted_citation", "inverted_attribution"}
    assert kinds["numeric_mismatch"]["original"] == "120" and kinds["numeric_mismatch"]["perturbed"] == "150"
    assert "N=150" in a and "| A | 120 |" in a  # Tabla intacta, Conclusion alterada
    assert "empeora" in a and "mejora la precision" not in a
    assert "10.1016/S0140-6736(97)11096-0" in a and ma["gray_refs"] == ["[4]", "[5]"]
    assert ma["clean_sha256"] != ma["perturbed_sha256"]
    json.dumps(ma)  # serializable


def test_perturbation_rejects_documents_without_the_needed_structure():
    with pytest.raises(GoldenError):
        perturb_document("# Solo texto\n\nSin tablas ni citas.")


def test_ece_basics():
    assert expected_calibration_error([], []) == 0.0
    assert expected_calibration_error([0.9] * 10, [True] * 9 + [False]) == pytest.approx(0.0)
    assert expected_calibration_error([0.9] * 10, [False] * 10) == pytest.approx(0.9)


async def test_golden_run_meets_thresholds_with_simulated_llm():
    text, manifest = perturb_document(CLEAN, name="clean_paper.md")
    state, verdict, _ = await make_engine().run(text, "golden.md", "markdown", run_id="golden1")
    rep = evaluate_golden(manifest, verdict, state)
    assert rep.detections == {"E1": True, "E2": True, "E3": True}, rep
    ok = rep.passes()
    assert ok["precision"] and ok["recall"] and ok["gray_false_ghost_rate"] and ok["ece"], rep
    assert rep.precision >= THRESHOLDS["precision"] and rep.recall >= THRESHOLDS["recall"]
    assert not rep.ece_evaluated and rep.n_ece < 10  # muestra minima para ECE: documento pequeno => no se evalua
    assert rep.n_gray == 2 and rep.gray_false_ghost_rate <= 0.05  # la literatura gris con URL NO es fantasma
    assert verdict.overall_verdict_label == "major_contradictions_or_gaps"


async def test_clean_document_has_no_critical_findings():
    state, verdict, _ = await make_engine().run(CLEAN, "clean.md", "markdown", run_id="golden0")
    assert not [c for c in verdict.contradictions if c.severity in ("high", "critical")]
    assert not [a for a in verdict.bibliography_audit if a.integrity_status == "retracted"
                or a.attribution_fidelity == "misrepresented_contradicts"]
    assert verdict.overall_verdict_label != "major_contradictions_or_gaps"
    gray = [a for a in verdict.bibliography_audit if a.resolution_status in ("unindexed_gray_literature", "unverified_gray_source")]
    assert {a.resolution_status for a in gray} == {"unindexed_gray_literature", "unverified_gray_source"}


def test_report_thresholds_helper():
    bad = GoldenReport(precision=0.5, recall=0.9, gray_false_ghost_rate=0.0, ece=0.2, n_ece=40)
    assert bad.passes() == {"precision": False, "recall": True, "gray_false_ghost_rate": True, "ece": False}
    assert not bad.all_pass()
    big = GoldenReport(precision=1, recall=1, gray_false_ghost_rate=0, ece=0.2, n_ece=50)
    assert big.ece_evaluated and big.passes()["ece"] is False
    assert GoldenReport(precision=0.8, recall=0.75, gray_false_ghost_rate=0.05, ece=0.15, n_ece=40).all_pass()  # fronteras inclusivas


@pytest.mark.real_llm
async def test_golden_with_real_llm_is_opt_in():  # pragma: no cover - requiere LLM real y red (pytest -m real_llm)
    pytest.skip("Defina CULSANS_LLM_MODEL/CULSANS_LLM_API_KEY y ejecute: pytest -m real_llm tests/evaluation")


EN_MD = """# A paper

## 4 Results

The new model is about 9% faster than the baseline. Prior work (Smith et al., 2019) showed that accuracy can be improved by small changes.

| Model | Speed |
|---|---|
| base | 1876 |

## 8 Conclusion

The model is about 9% faster than the baseline, and the approach scales.

## References

Smith, J. (2019). A paper about things. Journal of Tests.
"""


def test_perturbation_on_plain_text_without_table_numbers_author_year_and_english():
    text, m = perturb_document(EN_MD, name="en.md")
    kinds = {e["kind"]: e for e in m["errors"]}
    assert kinds["numeric_mismatch"]["original"] == "9%" and kinds["numeric_mismatch"]["perturbed"] == "11%"  # 9 x 1.25
    assert "about 11% faster" in text.split("## 8 Conclusion")[1] and "about 9% faster" in text.split("## 8 Conclusion")[0]
    e3 = kinds["inverted_attribution"]
    assert e3["detail"]["marker"] == "(Smith et al., 2019)" and "worse" not in e3["perturbed"] and "degraded" in e3["perturbed"]
    assert "This confirms earlier findings [1]." in text  # frase en ingles para un documento en ingles
    from culsans_research.evaluation.golden import is_english

    assert is_english(EN_MD) and not is_english("El metodo de la prueba es el de la tabla.")
