"""v3.1.1: carga de PDF (texto, listas, referencias partidas) e inventario de figuras. PDFs sinteticos, sin red."""

import asyncio

from culsans_research.adapters.parsers.pdf import PdfParser
from culsans_research.domain.schemas import RawDocumentInput
from culsans_research.ingestion.figures import analyze_pdf, figure_segments
from culsans_research.ingestion.load_report import build_load_report, reference_is_well_formed
from tests.unit.pdf_factory import figures_pdf, text_pdf

HDR = "Running Header Of The Paper 2020"


def raw(fmt="pdf"):
    return RawDocumentInput(run_id="r", source_uri_or_filename="x.pdf", raw_format=fmt, content_hash="h")


def parse(data: bytes):
    p = PdfParser(min_words_per_page=0)
    segs = asyncio.run(p.parse(raw(), data))
    return p, segs


PAGES = [
    [HDR, "Introduction", "Reproducibility matters for science and for engineering teams.",
     "The ACM defines three levels as follows:", "1. Same Team, Same Setup (STSE)", "2. Different Team, Same Setup (DTSE)",
     "3. Different Team, Different Setup (DTDE)", "A sentence that ends on this page without a period and", "1"],
    [HDR, "continues here after the break. We study repro-", "ducibility of workflows and non-", "functional requirements.",
     "References", "· Smith, J. (2020). A title about things. Journal of Tests, 3(1), 1-10.",
     "· Chard, K. (2020). Toward enabling reproducibility. Advances in Parallel", "Computing, 36, 766-", "2"],
    [HDR, "778. https://doi.org/10.3233/", "APC200107",
     "· Zed, A. (2019). Another title here. Science, 5, 1-2. http://example.org/a-", "b/c", "3"],
]


def test_text_reconstruction_lists_pagebreaks_hyphens_and_split_references():
    _, segs = parse(text_pdf(PAGES))
    body = "\n".join(s.text for s in segs if s.content_type == "prose")
    assert HDR not in body and "\n1\n" not in body  # cabeceras y numeros de pagina fuera
    for item in ("Same Team, Same Setup (STSE)", "Different Team, Same Setup (DTSE)", "Different Team, Different Setup (DTDE)"):
        assert item in body  # las listas numeradas NO se convierten en encabezados (antes se perdian)
    assert "without a period and continues here after the break" in body.replace("\n", " ")  # parrafo cortado por la pagina
    assert "reproducibility of workflows" in body.replace("\n", " ")  # des-guionado con el vocabulario del documento
    assert "non-functional" in body.replace("\n", " ")  # compuesto legitimo: se conserva el guion
    refs = [s.text for s in segs if s.content_type == "reference_entry"]
    assert len(refs) == 3  # antes: 4 (la continuacion "778. https://..." contaba como una entrada)
    chard = next(r for r in refs if r.startswith("Chard"))
    assert "766-778" in chard and chard.endswith("https://doi.org/10.3233/APC200107")
    assert next(r for r in refs if r.startswith("Zed")).endswith("http://example.org/a-b/c")
    assert all(reference_is_well_formed(r) for r in refs)


def test_load_report_flags_missing_text_and_suspicious_refs():
    p, segs = parse(text_pdf(PAGES))
    rep = build_load_report(segs, p.last_stats, 0)
    assert rep["pages"] == 3 and rep["references"] == 3 and rep["references_well_formed"] == 3 and not rep["degraded"]
    # cobertura de texto baja -> degradado con aviso
    bad = build_load_report(segs, {**p.last_stats, "chars_raw": 10 * sum(len(s.text) for s in segs)}, 0)
    assert bad["degraded"] and any("Cobertura de texto" in w for w in bad["warnings"])
    # muchas referencias sospechosas (>20 %) con >= 5 entradas
    from culsans_research.domain.schemas import DocumentSegment

    fake = [DocumentSegment(document_id="d", order_index=i, content_type="reference_entry", text=t) for i, t in enumerate(
        ["778. https://doi.org/10.1/x"] * 2 + ["Smith, J. (2020). A title about things. Journal, 3."] * 3)]
    sus = build_load_report(fake, {}, 100)
    assert sus["degraded"] and sus["references_suspicious_fraction"] == 0.4


def test_figure_inventory_classification_counts_and_dangling_mentions():
    inv, _ = analyze_pdf(figures_pdf())
    s = inv.summary()
    assert s["total"] == 6 and s["by_kind"] == {"table": 1, "chart": 1, "diagram": 0, "photo": 1, "logo_or_decor": 3, "unknown": 0}
    assert (s["relevant"], s["discarded"], s["ambiguous"]) == (2, 4, 0)
    by = {i.caption_label or i.kind + str(i.page): i for i in inv.items}
    assert by["Table 1"].relevance == "relevant" and "0.91" in by["Table 1"].text and "| A | 0.91 | 120 |" in by["Table 1"].text
    assert by["Figure 1"].kind == "chart" and by["Figure 1"].mentions == 1
    logos = [i for i in inv.items if i.kind == "logo_or_decor"]
    assert len(logos) == 3 and all("repetida en 3 paginas" in i.reason for i in logos)
    photo = next(i for i in inv.items if i.kind == "photo")
    assert photo.relevance == "discarded" and "foto del autor" in photo.reason and photo.page == 1
    assert inv.dangling_mentions == ["Figure 9"] and any("Figure 9" in w for w in inv.warnings)  # referencia colgante
    assert all(d["reason"] for d in s["discarded_items"]) and len(s["discarded_items"]) == 4


def test_discarded_items_generate_no_segments_and_relevant_ones_do():
    p, segs = parse(figures_pdf())
    figs = [s for s in segs if s.metadata.get("figure_id")]
    assert {s.content_type for s in figs} == {"table", "figure_caption"}
    tab = next(s for s in figs if s.content_type == "table")
    assert "Table 1: Results" in tab.text and "| B | 0.87 | 200 |" in tab.text
    discarded = {i.id for i in p.last_inventory.items if i.relevance == "discarded"}
    assert discarded and not discarded & {s.metadata["figure_id"] for s in figs}
    fig = p.last_stats["figures"]
    rep = build_load_report(segs, p.last_stats, 0)
    assert rep["figures"]["by_kind"]["table"] == 1 and any("Figure 9" in w for w in rep["warnings"])
    assert figure_segments(p.last_inventory, "d", 0)[0].order_index == 0 and fig["discarded"] == 4


async def test_review_with_llm_only_touches_ambiguous_raster_and_respects_cost():
    import io

    from culsans_research.adapters.llm.mock import DeterministicMockLLM
    from culsans_research.domain.state import ResearchRunState
    from culsans_research.ingestion.figures import review_with_llm
    from tests.unit.pdf_factory import new_pdf, png

    pdf = new_pdf()
    pdf.add_page()
    pdf.text(60, 100, "Plain page one with enough text to be a page.")
    pdf.image(io.BytesIO(png(200, 200, (10, 200, 10))), x=100, y=200, w=200, h=200)  # sin pie, sin autores: ambigua
    data = bytes(pdf.output())
    inv, _ = analyze_pdf(data)
    assert [i.relevance for i in inv.items] == ["ambiguous"] and inv.items[0].review == "unreviewed"

    llm = DeterministicMockLLM({"figure_review_v1": lambda s, u: {"relevance": "decorative", "reason": "ilustracion de adorno", "type": "logo_or_decor"}})
    state = ResearchRunState(run_id="r")
    assert await review_with_llm(data, inv, llm, state) == 1
    assert llm.calls[0]["n_images"] == "1" and state.tokens_used > 0 and state.cost_usd > 0  # registra tokens y coste
    it = inv.items[0]
    assert it.relevance == "discarded" and it.review == "llm" and "adorno" in it.reason
    assert figure_segments(inv, "d", 0) == []

    # sin presupuesto no se llama al LLM
    inv2, _ = analyze_pdf(data)
    broke = ResearchRunState(run_id="r", cost_usd=10.0)
    llm2 = DeterministicMockLLM({"figure_review_v1": lambda s, u: {"relevance": "relevant", "reason": "x", "type": "chart"}})
    assert await review_with_llm(data, inv2, llm2, broke) == 0 and llm2.calls == []
    assert inv2.items[0].review == "unreviewed"  # sin el flag/techo, las ambiguas se conservan sin revisar


def test_analyze_figures_flag_requires_external_consent(tmp_path, monkeypatch, capsys):
    from culsans_research import cli

    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "samples").mkdir(parents=True)
    f = tmp_path / "data" / "samples" / "a.md"
    f.write_text("# T\n\ntexto", encoding="utf-8")
    monkeypatch.setenv("CULSANS_LLM_MODEL", "anthropic/claude-sonnet-5-5")
    monkeypatch.setenv("CULSANS_LLM_API_KEY", "test-key-not-real")
    assert cli.main(["audit", str(f), "--analyze-figures"]) == 2  # aun dentro de data/samples exige el consentimiento
    assert "--allow-external-llm" in capsys.readouterr().err


def test_numbered_headings_wrapped_in_two_lines_are_detected_and_lists_stay_body():
    import re

    from pypdf import PdfReader

    from culsans_research.adapters.parsers.pdf import pdf_text_to_markdown

    pages = [[
        "1. Introduction", " ", "Some body text that is long enough to be a real paragraph of the paper, ending here.", " ",
        "2. Reproducibility vs Replicability: Various and Potentially", "Conflicting Definitions", " ",
        "A body paragraph of the second section that is also long enough to be a paragraph of text.",
        "The tasks are as follows:", "1. Alpha item", "2. Beta item", "3. Gamma item", " ",
        "3. Is one definition needed?", " ", "Closing paragraph that is long enough to count as prose in the document.",
    ]]
    import io

    md = pdf_text_to_markdown([p.extract_text() or "" for p in PdfReader(io.BytesIO(text_pdf(pages))).pages])
    heads = re.findall(r"(?m)^#+ (.*)$", md)
    assert heads == ["1. Introduction", "2. Reproducibility vs Replicability: Various and Potentially Conflicting Definitions",
                     "3. Is one definition needed?"]  # antes: 1 y 2 se confundian con una lista y el largo no se unia
    assert "1. Alpha item" in md and "3. Gamma item" in md and not any("Alpha" in h for h in heads)


def test_acl_references_without_markers_are_not_merged_or_split_wrongly():
    from culsans_research.adapters.parsers.pdf import assemble_references

    lines = [
        "Alexis Conneau, Douwe Kiela, and Antoine Bordes. 2017. Supervised Learning of Universal Sentence Representations. In",
        "Proceedings of the 2017 Conference on Empirical Methods, pages 670-680, Copenhagen, Denmark. Association for",
        "Computational Linguistics.",
        "Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova. 2018. BERT: Pre-training of Deep Bidirectional",
        "Transformers for Language Understanding. arXiv preprint arXiv:1810.04805.",
        "Ryan Kiros, Yukun Zhu, and Sanja Fidler. 2015. Skip-Thought Vectors. In Advances in Neural Information Processing",
        "Systems 28, pages 3294-3302. Curran Associates, Inc. Xin Li and Dan Roth. 2002. Learning Question Classifiers. In",
        "Proceedings of COLING, pages 1-7.",
    ]
    refs = assemble_references(lines)
    assert len(refs) == 4
    assert refs[0].endswith("Association for Computational Linguistics.") and refs[0].startswith("Alexis Conneau")
    assert refs[1].startswith("Jacob Devlin") and refs[1].endswith("arXiv:1810.04805.")
    assert refs[2].endswith("Curran Associates, Inc.") and refs[3].startswith("Xin Li and Dan Roth. 2002.")  # cola editorial devuelta a su dueña


def test_table_cells_keep_their_positions_after_graphic_operators():
    """Regresion (primera corrida real): pypdf entrega posicion (0, 0) al texto de celdas dibujadas con ``re S``; sin posicion las
    columnas numericas de las tablas se perdian y data_check recibia tablas rotas."""
    import io

    import pypdf

    from culsans_research.ingestion.figures import _page_fragments, _show_positions

    page = pypdf.PdfReader(io.BytesIO(figures_pdf())).pages[1]
    shown = [f for f in _page_fragments(page) if f.text in {"model", "acc", "n", "0.91", "120"}]
    assert len(shown) == 5 and all(f.x > 0 and f.y > 0 for f in shown)
    xs = {f.text: round(f.x) for f in shown}
    assert xs["model"] < xs["acc"] < xs["n"] and xs["0.91"] == xs["acc"] and xs["120"] == xs["n"]
    assert _show_positions(page) is not None
