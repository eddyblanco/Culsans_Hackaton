"""PDFs sinteticos (fpdf2 + Pillow, sin red) para probar la carga: figuras, tablas, listas y referencias partidas."""

from __future__ import annotations

import io

from fpdf import FPDF
from PIL import Image


def png(w: int, h: int, color) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, "PNG")
    return buf.getvalue()


def new_pdf() -> FPDF:
    pdf = FPDF(unit="pt", format="A4")
    pdf.set_auto_page_break(False)
    pdf.set_font("helvetica", size=11)
    return pdf


def figures_pdf() -> bytes:
    pdf = new_pdf()
    logo = io.BytesIO(png(40, 40, (200, 30, 30)))
    for page in (1, 2, 3):
        pdf.add_page()
        pdf.image(io.BytesIO(logo.getvalue()), x=40, y=20, w=40, h=40)  # logo repetido en la cabecera
        if page == 1:
            pdf.text(150, 80, "A study of things that matter")
            pdf.text(150, 110, "Jane Doe, University of Somewhere, jane@example.org")
            pdf.image(io.BytesIO(png(160, 160, (90, 120, 200))), x=420, y=70, w=120, h=120)  # foto del autor: sin pie
            pdf.text(60, 260, "As shown in Figure 1 the accuracy grows with epochs, see also Table 1.")
            pdf.text(60, 280, "A deeper analysis in Figure 9 is left to the appendix.")
        if page == 2:
            pdf.text(60, 120, "Table 1: Results of the experiment.")
            pdf.set_xy(60, 130)
            for row in (("model", "acc", "n"), ("A", "0.91", "120"), ("B", "0.87", "200")):
                for cell in row:
                    pdf.cell(80, 18, cell, border=1)
                pdf.ln(18)
                pdf.set_x(60)
            # grafico vectorial: ejes y barras
            pdf.line(80, 520, 80, 360)
            pdf.line(80, 520, 330, 520)
            for i, h in enumerate((60, 90, 120, 140)):
                pdf.rect(100 + i * 55, 520 - h, 40, h, style="F")
            pdf.text(60, 545, "Figure 1: Accuracy plot over training epochs.")
        if page == 3:
            pdf.text(60, 120, "Closing remarks without any figure.")
    return bytes(pdf.output())


def text_pdf(pages: list[list[str]]) -> bytes:
    """Cada pagina es una lista de lineas de texto (una por renglon)."""
    pdf = new_pdf()
    for lines in pages:
        pdf.add_page()
        y = 60
        for ln in lines:
            pdf.text(60, y, ln)
            y += 16
    return bytes(pdf.output())
