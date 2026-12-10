"""Golden suite (v3.1 A7): perturbaciones sembradas y reproducibles sobre un Markdown/texto limpio.

Tres errores conocidos, registrados en un manifest JSON:
  1. ``numeric_mismatch``: una cifra de la Tabla se altera en la Conclusion (+25%).
  2. ``retracted_citation``: una cita REAL retractada (Crossref / Retraction Watch) se anade a la bibliografia y al texto.
  3. ``inverted_attribution``: se invierte la direccion de lo que se atribuye a un trabajo citado.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

# Ejemplo documentado: Wakefield et al., Lancet 1998, retractado en 2010 (verificar en Retraction Watch/Crossref).
DEFAULT_RETRACTED = {
    "doi": "10.1016/S0140-6736(97)11096-0",
    "title": "Ileal-lymphoid-nodular hyperplasia, non-specific colitis, and pervasive developmental disorder in children",
    "authors": ["Wakefield, A. J.", "Murch, S. H.", "Anthony, A."], "year": 1998, "venue": "The Lancet",
}
POLARITY_PAIRS = [
    ("mejora", "empeora"), ("aumenta", "disminuye"), ("supera", "queda por debajo de"), ("reduce", "incrementa"),
    ("improves", "worsens"), ("increases", "decreases"), ("outperforms", "underperforms"), ("reduces", "increases"),
    ("faster", "slower"), ("better", "worse"), ("higher", "lower"), ("improved", "degraded"),
]
AUTHOR_YEAR_CITE = re.compile(r"\(([A-Z][A-Za-z\-]+(?: et al\.)?,? \d{4}[a-z]?)\)|([A-Z][A-Za-z\-]+(?: et al\.)?) \((\d{4})\)")
_NUM = re.compile(r"(?<![\w.])\d{1,3}(?:,\d{3})*(?:\.\d+)?%?(?![\w])")
_CITE = re.compile(r"\[(\d+(?:[,\-–]\d+)*)\]")
_INT = re.compile(r"(?<![\d.])\d{2,}(?![\d.])")


class GoldenError(ValueError):
    """El documento no admite la perturbacion pedida (p. ej. no tiene tabla ni referencias)."""


@dataclass
class SeededError:
    id: str
    kind: str  # numeric_mismatch | retracted_citation | inverted_attribution
    severity: str
    original: str
    perturbed: str
    detail: dict[str, Any] = field(default_factory=dict)


def _split_sections(text: str) -> list[tuple[str, str]]:
    parts = re.split(r"(?m)^(#{1,6}\s+.*)$", text)
    out, head = [], ""
    for i, p in enumerate(parts):
        if i % 2 == 1:
            head = p
        else:
            out.append((head, p))
    return out


def _next_ref_number(text: str) -> int:
    nums = [int(n) for n in re.findall(r"(?m)^\s*\[(\d+)\]", text)]
    return (max(nums) if nums else 0) + 1


def _conclusion_block(text: str):
    return re.search(r"(?mis)^#{1,6}\s+(?:\d+\.?\s*)?(?:conclusi[oó]n(?:es)?|conclusions?|discusi[oó]n|discussion).*?(?=^#{1,6}\s|\Z)", text)


def _alter(num: str) -> str:
    pct = num.endswith("%")
    core = num.rstrip("%").replace(",", "")
    val = float(core) * 1.25
    out = f"{val:.{len(core.split('.')[1])}f}" if "." in core else str(int(round(val)))
    if "," in num and "." not in core:
        out = f"{int(out):,}"
    return out + ("%" if pct else "")


def seed_numeric_mismatch(text: str) -> tuple[str, SeededError]:
    """Altera en la Conclusion una cifra que figura en una Tabla (filas ``|``) o, en su defecto, en el texto de Resultados."""
    concl = _conclusion_block(text)
    if not concl:
        raise GoldenError("se necesita una seccion de Conclusiones/Conclusion")
    block = concl.group(0)
    outside = text.replace(block, "")
    table_nums = {m.group(0) for line in text.splitlines() if line.strip().startswith("|") for m in _NUM.finditer(line)}
    pool = table_nums | {m.group(0) for m in _NUM.finditer(outside)}  # tablas y texto de resultados fuera de la conclusion
    in_block = [m.group(0) for m in _NUM.finditer(block)]
    shared = [n for n in dict.fromkeys(in_block) if n in pool and (n.endswith("%") or len(n.replace(",", "").replace(".", "")) >= 2)]
    if not shared:
        raise GoldenError("ninguna cifra de la conclusion aparece en tablas/resultados")
    shared.sort(key=lambda n: (not n.endswith("%"), "." in n, -len(n)))  # porcentajes, luego enteros, luego decimales
    old = shared[0]
    new = _alter(old)
    new_block = re.sub(rf"(?<![\w.]){re.escape(old)}(?![\w])", new, block, count=1)
    ctx = re.search(rf".{{0,40}}(?<![\w.]){re.escape(old)}(?![\w]).{{0,25}}", block)
    return text.replace(block, new_block, 1), SeededError(
        id="E1", kind="numeric_mismatch", severity="high", original=old, perturbed=new,
        detail={"table_value": old, "conclusion_value": new, "conclusion_context": (ctx.group(0) if ctx else "").strip().replace("\n", " ")})


def is_english(text: str) -> bool:
    low = text.lower()
    return low.count(" the ") + low.count(" of ") > low.count(" el ") + low.count(" de ") + low.count(" la ")


def seed_retracted_citation(text: str, work: dict[str, Any] | None = None) -> tuple[str, SeededError]:
    w = work or DEFAULT_RETRACTED
    english = is_english(text)
    n = _next_ref_number(text)
    ref = f"[{n}] {', '.join(w['authors'])} ({w['year']}). {w['title']}. {w.get('venue', '')}. doi:{w['doi']}"
    m = re.search(r"(?mis)^(#{1,6}\s+(?:\d+\.?\s*)?(?:referencias|references|bibliograf[ií]a|bibliography)\b.*?)(?=^#{1,6}\s|\Z)", text)
    if m is None:
        raise GoldenError("el documento no tiene seccion de Referencias")
    block = m.group(1).rstrip("\n")  # la referencia entra al final de la seccion de Referencias (no del documento)
    text = text.replace(m.group(1), block + "\n" + ref + "\n\n", 1)
    concl = re.search(r"(?mis)^(#{1,6}\s+(?:\d+\.?\s*)?(?:conclusi[oó]n(?:es)?|conclusions?)\b[^\n]*\n+)(.*?)(?=^#{1,6}\s|\Z)", text)
    sentence = f"This confirms earlier findings [{n}]." if english else f"Esto confirma hallazgos previos [{n}]."
    if concl:
        body = concl.group(2).rstrip("\n")
        text = text.replace(concl.group(0), concl.group(1) + body + " " + sentence + "\n\n", 1)
    else:
        text = text.replace(m.group(1), f"## Conclusiones\n\n{sentence}\n\n" + m.group(1), 1)
    return text, SeededError(
        id="E2", kind="retracted_citation", severity="critical", original="", perturbed=ref,
        detail={"doi": w["doi"], "marker": f"[{n}]", "sentence": sentence, "source": "Crossref / Retraction Watch (verificar)"})


def seed_inverted_attribution(text: str) -> tuple[str, SeededError]:
    """Invierte un verbo direccional en una frase que atribuye algo a un trabajo citado ([n] o (Autor et al., 2019))."""
    for sent in re.split(r"(?<=[.!?])\s+", text):
        if sent.lstrip().startswith(("|", "#")):
            continue
        cite = _CITE.search(sent) or AUTHOR_YEAR_CITE.search(sent)
        if not cite:
            continue
        for a, b in POLARITY_PAIRS:
            m = re.search(rf"\b{re.escape(a)}\b", sent, re.IGNORECASE)
            if m:
                new = sent[: m.start()] + b + sent[m.end():]
                return text.replace(sent, new, 1), SeededError(
                    id="E3", kind="inverted_attribution", severity="high", original=sent, perturbed=new,
                    detail={"marker": cite.group(0), "from": a, "to": b})
    raise GoldenError("no hay una frase con cita y verbo direccional invertible")


def perturb_document(text: str, retracted: dict[str, Any] | None = None, name: str = "document") -> tuple[str, dict[str, Any]]:
    """Aplica las 3 perturbaciones (en orden estable) y devuelve (texto, manifest)."""
    clean_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    errors: list[SeededError] = []
    for fn in (seed_inverted_attribution, seed_numeric_mismatch):  # antes de anadir la referencia retractada
        text, err = fn(text)
        errors.append(err)
    text, err = seed_retracted_citation(text, retracted)
    errors.append(err)
    errors.sort(key=lambda e: e.id)
    manifest = {
        "source": name, "clean_sha256": clean_hash, "perturbed_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "errors": [e.__dict__ for e in errors], "gray_refs": detect_gray_refs(text),
    }
    return text, manifest


def detect_gray_refs(text: str) -> list[str]:
    """Marcadores de referencias de literatura gris (sin DOI y con URL): su tasa de falsos fantasma se mide en la suite."""
    from culsans_research.bibliography.gray import extract_url

    out = []
    in_refs = False
    for line in text.splitlines():
        if re.match(r"^#{1,6}\s+(referencias|references|bibliograf)", line, re.IGNORECASE):
            in_refs = True
            continue
        if in_refs and (m := re.match(r"^\s*(\[\d+\])", line)) and "10." not in line and extract_url(line):
            out.append(m.group(1))
    return out


def pdf_to_markdown(data: bytes) -> str:
    """Markdown del texto extraido de un PDF (misma lectura que usa la auditoria): encabezados por seccion, prosa, tablas y
    referencias una por linea. Sirve para sembrar errores cuando editar el PDF es inviable."""
    import asyncio

    from culsans_research.adapters.parsers.pdf import PdfParser
    from culsans_research.domain.schemas import RawDocumentInput

    raw = RawDocumentInput(run_id="golden", source_uri_or_filename="x.pdf", raw_format="pdf", content_hash="h")
    segs = asyncio.run(PdfParser().parse(raw, data))
    out: list[str] = []
    refs: list[str] = []
    extras: list[str] = []
    last = None
    for s in sorted(segs, key=lambda s: s.order_index):
        leaf = s.heading_path[-1] if s.heading_path else None
        if s.content_type == "reference_entry":
            refs.append(s.text)
        elif s.metadata.get("figure_id"):  # tablas y pies del inventario: van al final, fuera de Referencias
            extras += [s.text, ""]
        else:
            if leaf and leaf != last:
                out += [f"## {leaf}", ""]
                last = leaf
            out += [s.text.replace("\n", " ") if s.content_type == "prose" else s.text, ""]
    if refs:
        out += ["## References", "", *refs, ""]
    if extras:  # seccion de tipo 'appendix' para que no se mezcle con la bibliografia
        out += ["## Appendix: extracted tables and figures", "", *extras]
    return "\n".join(out)
