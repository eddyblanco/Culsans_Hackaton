"""Inventario y relevancia de tablas, graficos e imagenes de un PDF (v3.1.1), solo con ``pypdf`` (BSD; sin AGPL).

1. INVENTARIO por pagina: imagenes embebidas (con su caja, via recorrido del flujo de contenido), figuras vectoriales
   (rutas de dibujo agrupadas por cercania), tablas (rejillas dibujadas o columnas alineadas de texto) y sus pies
   ("Figure|Fig.|Figura|Table|Tabla N ..."), numero de menciones en el texto y repeticion en varias paginas.
2. RELEVANCIA con reglas deterministas baratas: relevante (pie numerado), descartable (repetida en varias paginas = logo o
   cabecera; < 2 % del area de la pagina; foto en la primera pagina junto al bloque de autores sin pie ni mencion) o
   ambigua (se conserva con la marca ``unreviewed``). La revision opcional con LLM esta en ``review_with_llm``.
3. Los elementos descartados NO generan segmentos; quedan en el inventario con su motivo.
"""

from __future__ import annotations

import hashlib
import io
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

from culsans_research.domain.schemas import DocumentSegment

SMALL_AREA = 0.02  # fraccion del area de la pagina por debajo de la cual un elemento sin pie es decoracion
MERGE_GAP = 8.0  # pt: rutas a menos de esta distancia pertenecen al mismo dibujo
CAPTION_RE = re.compile(r"^\s*(Figure|Fig\.?|Figura|Table|Tabla)\s*(\d+[A-Za-z]?)\s*[.:\-–—)]?\s*(.*)$", re.IGNORECASE)
MENTION_RE = re.compile(r"\b(Figure|Fig\.?|Figura|Table|Tabla)s?\s*(\d+)", re.IGNORECASE)
AUTHOR_HINT = re.compile(r"@|\b(university|universidad|institute|instituto|department|dept\.?|laborator|college|school of|"
                         r"facultad|corresponding author)\b", re.IGNORECASE)
CHART_WORDS = re.compile(r"\b(plot|chart|graph|curve|histogram|accuracy|trend|scatter|boxplot|grafico|gráfico|curva)\b", re.IGNORECASE)
DIAGRAM_WORDS = re.compile(r"\b(diagram|architecture|workflow|pipeline|overview|framework|schema|diagrama|arquitectura|esquema|flujo)\b",
                           re.IGNORECASE)

Matrix = tuple[float, float, float, float, float, float]


def _mul(m1: Matrix, m2: Matrix) -> Matrix:
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (a1 * a2 + b1 * c2, a1 * b2 + b1 * d2, c1 * a2 + d1 * c2, c1 * b2 + d1 * d2,
            e1 * a2 + f1 * c2 + e2, e1 * b2 + f1 * d2 + f2)


def _pt(m: Matrix, x: float, y: float) -> tuple[float, float]:
    return (m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5])


def _bbox(points: list[tuple[float, float]]) -> tuple[float, float, float, float]:
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    return (min(xs), min(ys), max(xs), max(ys))


def _gap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    dx = max(a[0] - b[2], b[0] - a[2], 0.0)
    dy = max(a[1] - b[3], b[1] - a[3], 0.0)
    return max(dx, dy)


def _union(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


@dataclass
class FigureItem:
    id: str
    kind: str  # table | chart | diagram | photo | logo_or_decor | unknown
    page: int  # 1-based
    bbox: tuple[float, float, float, float]
    rel_area: float
    source: str  # image | vector | text_table | ruled_table
    caption: str = ""
    caption_label: str = ""  # "Figure 3" / "Table 1"
    mentions: int = 0
    repeated_pages: list[int] = field(default_factory=list)
    relevance: str = "ambiguous"  # relevant | discarded | ambiguous
    review: str = "rules"  # rules | unreviewed | llm
    reason: str = ""
    text: str = ""  # tablas: reconstruccion en Markdown
    image_name: str = ""
    image_hash: str = ""

    def public(self) -> dict[str, Any]:
        d = asdict(self)
        d["bbox"] = [round(v, 1) for v in self.bbox]
        d["rel_area"] = round(self.rel_area, 4)
        d.pop("image_hash", None)
        d["text"] = self.text[:200]
        return d


@dataclass
class FigureInventory:
    items: list[FigureItem] = field(default_factory=list)
    dangling_mentions: list[str] = field(default_factory=list)  # "Figure 9" mencionada pero inexistente
    unmentioned: list[str] = field(default_factory=list)  # figuras relevantes sin mencion en el texto
    warnings: list[str] = field(default_factory=list)
    backend: str = "pypdf"

    def summary(self) -> dict[str, Any]:
        kinds = Counter(i.kind for i in self.items)
        rel = Counter(i.relevance for i in self.items)
        return {
            "total": len(self.items), "by_kind": {k: kinds.get(k, 0) for k in
                                                  ("table", "chart", "diagram", "photo", "logo_or_decor", "unknown")},
            "relevant": rel.get("relevant", 0), "discarded": rel.get("discarded", 0), "ambiguous": rel.get("ambiguous", 0),
            "discarded_items": [{"id": i.id, "page": i.page, "kind": i.kind, "reason": i.reason}
                                for i in self.items if i.relevance == "discarded"],
            "dangling_mentions": self.dangling_mentions, "relevant_unmentioned": self.unmentioned,
            "warnings": self.warnings, "backend": self.backend,
        }


# ------------------------------------------------------------------ extraccion por pagina
@dataclass
class _Path:
    bbox: tuple[float, float, float, float]
    thin_h: bool
    thin_v: bool
    is_rect: bool
    filled: bool = False


@dataclass
class _Frag:
    x: float
    y: float
    size: float
    text: str


def _walk_stream(reader, content, resources, ctm: Matrix, depth: int, images: list, paths: list) -> None:
    from pypdf.generic import ContentStream

    try:
        cs = ContentStream(content, reader)
    except Exception:  # noqa: BLE001 - flujo ilegible: se omite la pagina
        return
    stack: list[Matrix] = []
    cur: list[tuple[float, float]] = []
    simple_line = True
    rect_only = False
    for operands, op in cs.operations:
        if op == b"q":
            stack.append(ctm)
        elif op == b"Q":
            ctm = stack.pop() if stack else ctm
        elif op == b"cm" and len(operands) == 6:
            ctm = _mul(tuple(float(v) for v in operands), ctm)  # type: ignore[arg-type]
        elif op == b"Do":
            xobj = (resources or {}).get("/XObject", {})
            try:
                obj = xobj[operands[0]].get_object()
            except Exception:  # noqa: BLE001
                continue
            sub = obj.get("/Subtype")
            if sub == "/Image":
                data = b""
                try:
                    data = obj.get_data()
                except Exception:  # noqa: BLE001
                    pass
                images.append({"bbox": _bbox([_pt(ctm, 0, 0), _pt(ctm, 1, 0), _pt(ctm, 0, 1), _pt(ctm, 1, 1)]),
                               "name": str(operands[0]), "hash": hashlib.sha1(data).hexdigest() if data else str(operands[0]),
                               "w": obj.get("/Width"), "h": obj.get("/Height")})
            elif sub == "/Form" and depth < 2:
                m = obj.get("/Matrix")
                fm: Matrix = tuple(float(v) for v in m) if m else (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)  # type: ignore[assignment]
                _walk_stream(reader, obj, obj.get("/Resources", resources), _mul(fm, ctm), depth + 1, images, paths)
        elif op == b"INLINE IMAGE":
            images.append({"bbox": _bbox([_pt(ctm, 0, 0), _pt(ctm, 1, 0), _pt(ctm, 0, 1), _pt(ctm, 1, 1)]),
                           "name": "inline", "hash": "inline", "w": None, "h": None})
        elif op == b"m" and len(operands) == 2:
            cur = [_pt(ctm, float(operands[0]), float(operands[1]))]
            simple_line, rect_only = True, False
        elif op == b"l" and len(operands) == 2:
            cur.append(_pt(ctm, float(operands[0]), float(operands[1])))
        elif op in (b"c", b"v", b"y"):
            for i in range(0, len(operands) - 1, 2):
                cur.append(_pt(ctm, float(operands[i]), float(operands[i + 1])))
            simple_line = False
        elif op == b"re" and len(operands) == 4:
            x, y, w, h = (float(v) for v in operands)
            cur += [_pt(ctm, x, y), _pt(ctm, x + w, y + h), _pt(ctm, x + w, y), _pt(ctm, x, y + h)]
            rect_only = True
        elif op in (b"S", b"s", b"f", b"F", b"f*", b"B", b"B*", b"b", b"b*"):
            if cur:
                bb = _bbox(cur)
                w, h = bb[2] - bb[0], bb[3] - bb[1]
                paths.append(_Path(bb, w > 4 * max(h, 0.5) and h <= 3.0 or (simple_line and h < 1.0 and w > 3),
                                   h > 4 * max(w, 0.5) and w <= 3.0 or (simple_line and w < 1.0 and h > 3), rect_only,
                                   op in (b"f", b"F", b"f*", b"B", b"B*", b"b", b"b*")))
            cur = []
        elif op == b"n":
            cur = []


def _mat_mul(a: list[float], b: list[float]) -> list[float]:
    """Producto de matrices PDF [a b c d e f]: aplica ``a`` y despues ``b``."""
    return [a[0] * b[0] + a[1] * b[2], a[0] * b[1] + a[1] * b[3], a[2] * b[0] + a[3] * b[2], a[2] * b[1] + a[3] * b[3],
            a[4] * b[0] + a[5] * b[2] + b[4], a[4] * b[1] + a[5] * b[3] + b[5]]


def _show_positions(page) -> list[tuple[float, float, float]] | None:
    """Posicion (x, y, tamano) de CADA operador que muestra texto (Tj, TJ, ', "), siguiendo CTM, Tm, Td, TD, T*, TL y Tf.

    pypdf devuelve en el visitor una matriz de texto sin actualizar (0, 0) para el texto de bloques BT/ET que siguen a
    operadores graficos (celdas de tabla dibujadas con ``re S``): sin posicion no hay columnas. Devuelve None si no se puede leer."""
    try:
        from pypdf.generic import ContentStream

        cs = ContentStream(page.get_contents(), page.pdf)
        ops = cs.operations
    except Exception:  # noqa: BLE001
        return None
    ident = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    ctm, stack = list(ident), []
    tm, tlm, leading, size = list(ident), list(ident), 0.0, 10.0
    out: list[tuple[float, float, float]] = []

    def emit() -> None:
        m = _mat_mul(tm, ctm)
        out.append((m[4], m[5], size))

    for operands, op in ops:
        try:
            if op == b"q":
                stack.append(list(ctm))
            elif op == b"Q":
                ctm = stack.pop() if stack else list(ident)
            elif op == b"cm":
                ctm = _mat_mul([float(v) for v in operands], ctm)
            elif op == b"BT":
                tm, tlm = list(ident), list(ident)
            elif op == b"Tf":
                size = abs(float(operands[1])) or size
            elif op == b"TL":
                leading = float(operands[0])
            elif op in (b"Td", b"TD"):
                tx, ty = float(operands[0]), float(operands[1])
                if op == b"TD":
                    leading = -ty
                tlm = _mat_mul([1.0, 0.0, 0.0, 1.0, tx, ty], tlm)
                tm = list(tlm)
            elif op == b"Tm":
                tm = [float(v) for v in operands]
                tlm = list(tm)
            elif op == b"T*":
                tlm = _mat_mul([1.0, 0.0, 0.0, 1.0, 0.0, -leading], tlm)
                tm = list(tlm)
            elif op in (b"Tj", b"TJ"):
                emit()
            elif op in (b"'", b'"'):
                tlm = _mat_mul([1.0, 0.0, 0.0, 1.0, 0.0, -leading], tlm)
                tm = list(tlm)
                emit()
        except (ValueError, IndexError, TypeError):
            return None
    return out


def _page_fragments(page) -> list[_Frag]:
    calls: list[tuple[str, float, float, float]] = []  # (texto, x_visitor, y_visitor, tamano) de TODAS las llamadas

    def visitor(text, cm, tm, font_dict, font_size):
        x = tm[4] * cm[0] + tm[5] * cm[2] + cm[4]
        y = tm[4] * cm[1] + tm[5] * cm[3] + cm[5]
        calls.append((text or "", x, y, float(font_size or 10)))

    try:
        page.extract_text(visitor_text=visitor)
    except Exception:  # noqa: BLE001
        pass
    shown = [c for c in calls if c[0] != "" and c[0] != "\n"]
    own = _show_positions(page)
    exact = own is not None and len(own) == len(shown)  # una llamada del visitor por operador de texto
    frags: list[_Frag] = []
    for i, (text, x, y, size) in enumerate(shown):
        t = text.strip("\n")
        if not t.strip():
            continue
        if exact:
            x, y, own_size = own[i]  # type: ignore[index]
            size = size or own_size
        frags.append(_Frag(x, y, size, t.strip()))
    return frags


def _group_lines(frags: list[_Frag], tol: float = 2.5) -> list[list[_Frag]]:
    lines: list[list[_Frag]] = []
    for f in sorted(frags, key=lambda f: (-f.y, f.x)):
        if lines and abs(lines[-1][0].y - f.y) <= tol:
            lines[-1].append(f)
        else:
            lines.append([f])
    for ln in lines:
        ln.sort(key=lambda f: f.x)
    return lines


def _line_text(line: list[_Frag]) -> str:
    return " ".join(f.text for f in line)


def _line_bbox(line: list[_Frag]) -> tuple[float, float, float, float]:
    size = max(f.size for f in line)
    x1 = max(f.x + len(f.text) * size * 0.5 for f in line)
    return (min(f.x for f in line), min(f.y for f in line) - size * 0.2, x1, max(f.y for f in line) + size)


def table_markdown(frags: list[_Frag], bbox: tuple[float, float, float, float], pad: float = 3.0) -> str:
    """Reconstruye una tabla en Markdown con los fragmentos de texto dentro de ``bbox`` (filas por y, columnas por x)."""
    inside = [f for f in frags if bbox[0] - pad <= f.x <= bbox[2] + pad and bbox[1] - pad <= f.y <= bbox[3] + pad]
    rows = _group_lines(inside)
    if not rows:
        return ""
    starts = sorted(f.x for r in rows for f in r)
    cols: list[float] = []
    for x in starts:
        if not cols or x - cols[-1] > 8.0:
            cols.append(x)
    out: list[list[str]] = []
    for r in rows:
        cells = [""] * len(cols)
        for f in r:
            j = max(i for i, c in enumerate(cols) if c <= f.x + 8.0) if any(c <= f.x + 8.0 for c in cols) else 0
            cells[j] = (cells[j] + " " + f.text).strip()
        out.append(cells)
    md = ["| " + " | ".join(out[0]) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(r) + " |" for r in out[1:]]
    return "\n".join(md)


def _text_tables(lines: list[list[_Frag]]) -> list[tuple[float, float, float, float]]:
    """Tablas sin rejilla dibujada: >=3 filas consecutivas con >=3 fragmentos separados y columnas alineadas."""
    def row_ok(ln):
        return len(ln) >= 3 and all(b.x - (a.x + len(a.text) * a.size * 0.5) >= 8 for a, b in zip(ln, ln[1:], strict=False))

    out, run = [], []
    for ln in lines + [[]]:
        if ln and row_ok(ln) and (not run or (len(ln) == len(run[-1]) and
                                                sum(abs(a.x - b.x) <= 6 for a, b in zip(ln, run[-1], strict=True)) >= len(ln) - 1)):
            run.append(ln)
            continue
        if len(run) >= 3:
            bb = _line_bbox(run[0])
            for r in run[1:]:
                bb = _union(bb, _line_bbox(r))
            out.append(bb)
        run = [ln] if ln and row_ok(ln) else []
    return out


def _cluster_paths(paths: list[_Path]) -> list[list[_Path]]:
    groups: list[list[_Path]] = []
    for p in paths:
        merged = [g for g in groups if any(_gap(p.bbox, q.bbox) <= MERGE_GAP for q in g)]
        if not merged:
            groups.append([p])
            continue
        base = merged[0]
        base.append(p)
        for g in merged[1:]:
            base.extend(g)
            groups.remove(g)
    return groups


def _is_grid(g: list[_Path]) -> bool:
    """Rejilla de tabla: lineas finas H/V que se cruzan, o >=4 celdas rectangulares SIN relleno de igual alto
    (las barras de un grafico van rellenas y con alturas distintas)."""
    h = sum(p.thin_h for p in g)
    v = sum(p.thin_v for p in g)
    cells = Counter(round(p.bbox[3] - p.bbox[1]) for p in g if p.is_rect and not p.filled and not (p.thin_h or p.thin_v))
    return (h >= 3 and v >= 2) or h >= 4 or (bool(cells) and max(cells.values()) >= 4)


def _classify_visual(caption: str) -> str:
    if CHART_WORDS.search(caption):
        return "chart"
    if DIAGRAM_WORDS.search(caption):
        return "diagram"
    return "unknown"


# ------------------------------------------------------------------ analisis del documento
def analyze_pdf(data: bytes) -> tuple[FigureInventory, dict[int, list[_Frag]]]:
    """Inventario completo de un PDF. Devuelve ``(inventario, fragmentos de texto por pagina)``."""
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    inv = FigureInventory()
    frags_by_page: dict[int, list[_Frag]] = {}
    captions: dict[int, list[dict[str, Any]]] = {}
    all_text_lines: list[str] = []
    raw: list[FigureItem] = []

    for pi, page in enumerate(reader.pages, start=1):
        pw, ph = float(page.mediabox.width), float(page.mediabox.height)
        parea = max(pw * ph, 1.0)
        frags = _page_fragments(page)
        frags_by_page[pi] = frags
        lines = _group_lines(frags)
        caps = []
        for ln in lines:
            txt = _line_text(ln)
            m = CAPTION_RE.match(txt)
            if m:
                bb = _line_bbox(ln)
                caps.append({"label": f"{'Table' if m.group(1).lower() in ('table', 'tabla') else 'Figure'} {m.group(2)}",
                             "kind": "table" if m.group(1).lower() in ("table", "tabla") else "figure",
                             "num": m.group(2), "text": txt.strip(), "bbox": bb, "used": False})
            else:
                all_text_lines.append(txt)
        captions[pi] = caps

        images: list[dict[str, Any]] = []
        paths: list[_Path] = []
        try:
            _walk_stream(reader, page.get_contents(), page.get("/Resources"), (1.0, 0.0, 0.0, 1.0, 0.0, 0.0), 0, images, paths)
        except Exception as e:  # noqa: BLE001
            inv.warnings.append(f"pagina {pi}: no se pudo recorrer el flujo grafico ({type(e).__name__})")

        n = 0

        def add(kind, bb, source, **kw):
            nonlocal n
            n += 1
            raw.append(FigureItem(id=f"p{pi}_{n}", kind=kind, page=pi, bbox=bb, rel_area=(bb[2] - bb[0]) * (bb[3] - bb[1]) / parea,
                                  source=source, **kw))

        for im in images:
            add("unknown", im["bbox"], "image", image_name=im["name"], image_hash=im["hash"])
        big = [p for p in paths if (p.bbox[2] - p.bbox[0]) * (p.bbox[3] - p.bbox[1]) < 0.85 * parea]  # fuera marcos de pagina
        grid_boxes = []
        for g in _cluster_paths(big):
            bb = g[0].bbox
            for p in g[1:]:
                bb = _union(bb, p.bbox)
            area = (bb[2] - bb[0]) * (bb[3] - bb[1]) / parea
            md = table_markdown(frags, bb) if _is_grid(g) else ""
            if md and md.count("|") >= 8:  # una rejilla sin texto dentro no es una tabla: es un dibujo
                grid_boxes.append(bb)
                add("table", bb, "ruled_table", text=md)
            elif len(g) >= 4 and area >= 0.01:
                add("unknown", bb, "vector")
        for bb in _text_tables(lines):
            if not any(_gap(bb, g) < 2 for g in grid_boxes):
                add("table", bb, "text_table", text=table_markdown(frags, bb))

    # --- pies de figura/tabla: el mas cercano del mismo tipo en la misma pagina (cada pie se usa una vez)
    for it in sorted(raw, key=lambda i: (i.page, -i.bbox[3])):
        want = "table" if it.kind == "table" else "figure"
        best, best_gap = None, 90.0
        for c in captions.get(it.page, []):
            if c["used"] or c["kind"] != want:
                continue
            ov = min(it.bbox[2], c["bbox"][2]) - max(it.bbox[0], c["bbox"][0])
            g = _gap(it.bbox, c["bbox"])
            if ov > -20 and g < best_gap:
                best, best_gap = c, g
        if best is not None:
            best["used"] = True
            it.caption, it.caption_label = best["text"], best["label"]
            if it.kind != "table":
                it.kind = _classify_visual(best["text"])
                if it.kind == "unknown":
                    it.kind = "diagram" if it.source == "vector" else "chart" if it.source == "image" else "unknown"

    # --- menciones en el texto (sin contar los propios pies)
    body = "\n".join(all_text_lines)
    mention_counts: Counter[str] = Counter()
    for m in MENTION_RE.finditer(body):
        mention_counts[f"{'Table' if m.group(1).lower() in ('table', 'tabla') else 'Figure'} {m.group(2)}"] += 1
    for it in raw:
        it.mentions = mention_counts.get(it.caption_label, 0) if it.caption_label else 0

    # --- repeticion entre paginas
    by_hash: dict[str, set[int]] = {}
    for it in raw:
        if it.source == "image":
            by_hash.setdefault(it.image_hash, set()).add(it.page)
        elif it.source == "vector":
            by_hash.setdefault(f"v{round(it.bbox[0] / 5)}-{round(it.bbox[1] / 5)}-{round(it.rel_area, 2)}", set()).add(it.page)
    for it in raw:
        key = it.image_hash if it.source == "image" else f"v{round(it.bbox[0] / 5)}-{round(it.bbox[1] / 5)}-{round(it.rel_area, 2)}"
        pages = by_hash.get(key, set())
        it.repeated_pages = sorted(pages) if len(pages) >= 2 and it.source in ("image", "vector") else []

    # --- relevancia
    first_lines = [ln for ln in _group_lines(frags_by_page.get(1, []))]
    author_lines = [_line_bbox(ln) for ln in first_lines if AUTHOR_HINT.search(_line_text(ln))]
    for it in raw:
        _decide(it, author_lines)
    inv.items = raw

    # --- referencias colgantes y figuras sin mencion
    existing = {i.caption_label for i in raw if i.caption_label}
    all_caps = {c["label"] for cs in captions.values() for c in cs}
    inv.dangling_mentions = sorted(k for k in mention_counts if k not in existing and k not in all_caps)
    inv.unmentioned = sorted(i.caption_label for i in raw if i.relevance == "relevant" and i.caption_label and i.mentions == 0)
    if inv.dangling_mentions:
        inv.warnings.append("El texto menciona elementos que no existen en el documento: " + ", ".join(inv.dangling_mentions))
    if inv.unmentioned:
        inv.warnings.append("Figuras/tablas relevantes sin mencion en el texto: " + ", ".join(inv.unmentioned))
    return inv, frags_by_page


def _decide(it: FigureItem, author_lines: list[tuple[float, float, float, float]]) -> None:
    if len(it.repeated_pages) >= 2 and not it.caption:
        it.kind, it.relevance, it.reason = "logo_or_decor", "discarded", f"repetida en {len(it.repeated_pages)} paginas (logo/cabecera)"
    elif it.caption_label:
        it.relevance, it.reason = "relevant", f"pie numerado ({it.caption_label})" + (f", {it.mentions} menciones" if it.mentions else "")
    elif it.rel_area < SMALL_AREA:
        it.kind, it.relevance, it.reason = "logo_or_decor", "discarded", f"area {it.rel_area:.1%} < {SMALL_AREA:.0%} de la pagina y sin pie"
    elif it.page == 1 and it.source == "image" and any(_gap(it.bbox, a) <= 150 for a in author_lines):
        it.kind, it.relevance, it.reason = "photo", "discarded", "imagen en la primera pagina junto al bloque de autores, sin pie ni mencion (foto del autor)"
    else:
        if it.kind == "unknown" and it.source == "image":
            it.kind = "photo" if it.rel_area >= 0.05 else "unknown"
        it.relevance, it.review, it.reason = "ambiguous", "unreviewed", "sin pie, mencion ni regla de descarte"


# ------------------------------------------------------------------ integracion
def figure_segments(inv: FigureInventory, document_id: str, start_index: int) -> list[DocumentSegment]:
    """Segmentos de los elementos conservados: tablas -> ``table``; el resto con pie -> ``figure_caption``.
    Los descartados NO generan segmentos."""
    out: list[DocumentSegment] = []
    idx = start_index
    for it in inv.items:
        if it.relevance == "discarded":
            continue
        meta = {"figure_id": it.id, "figure_kind": it.kind, "page": it.page, "review": it.review, "caption_label": it.caption_label}
        if it.kind == "table" and it.text:
            text, ctype = (it.caption + "\n" if it.caption else "") + it.text, "table"
        elif it.caption:
            text, ctype = it.caption, "figure_caption"
        else:
            continue
        out.append(DocumentSegment(document_id=document_id, order_index=idx, content_type=ctype, text=text,  # type: ignore[arg-type]
                                   heading_path=[it.caption_label] if it.caption_label else [], page_or_location=f"p{it.page}",
                                   metadata=meta))
        idx += 1
    return out


def safe_analyze(data: bytes) -> tuple[FigureInventory, dict[int, list[_Frag]]]:
    try:
        return analyze_pdf(data)
    except Exception as e:  # noqa: BLE001 - el inventario es complementario: nunca detiene la auditoria
        inv = FigureInventory()
        inv.warnings.append(f"No se pudo inventariar figuras/tablas ({type(e).__name__}); se continua solo con el texto.")
        return inv, {}


# ------------------------------------------------------------------ revision opcional con LLM (--analyze-figures)
async def review_with_llm(data: bytes, inv: FigureInventory, llm, state, max_items: int = 8) -> int:
    """Revisa SOLO las ambiguas de tipo raster con el LLM (imagen reducida, salida JSON estricta). Respeta el techo de coste
    y registra tokens. Devuelve cuantas se revisaron. Las vectoriales no se pueden renderizar sin motor grafico: quedan unreviewed."""
    from typing import Literal

    from pydantic import BaseModel

    from culsans_research.agents.llm_utils import call_validated
    from culsans_research.domain.schemas import StrictModel

    class FigureReview(StrictModel):
        relevance: Literal["relevant", "decorative"]
        reason: str
        type: Literal["table", "chart", "diagram", "photo", "logo_or_decor", "unknown"]

    assert issubclass(FigureReview, BaseModel)
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    done = 0
    for it in inv.items:
        if it.relevance != "ambiguous" or it.source != "image" or done >= max_items:
            continue
        if state.cost_usd >= state.budget.max_cost_usd * (1.0 - state.budget.closing_reserve):
            inv.warnings.append("Revision de figuras detenida por el techo de coste.")
            break
        jpeg = _extract_jpeg(reader, it)
        if jpeg is None:
            continue
        try:
            res = await call_validated(
                llm, task="figure_review_v1", response_model=FigureReview, images=[jpeg],
                system="Decide si la imagen de un articulo cientifico aporta al contenido (grafico, diagrama, tabla, ilustracion "
                       "de resultados) o es decorativa (foto de persona, logo, adorno). Responde solo el JSON pedido.",
                user=f"Pagina {it.page}. Tipo provisional: {it.kind}. No hay pie de figura.")
        except Exception:  # noqa: BLE001 - la revision es opcional
            continue
        state.charge(res)
        v = res.value
        it.review, it.kind = "llm", v.type  # type: ignore[attr-defined]
        if v.relevance == "decorative":  # type: ignore[attr-defined]
            it.relevance, it.reason = "discarded", f"LLM: {v.reason}"  # type: ignore[attr-defined]
        else:
            it.relevance, it.reason = "relevant", f"LLM: {v.reason}"  # type: ignore[attr-defined]
        done += 1
    return done


def _extract_jpeg(reader, it: FigureItem, max_side: int = 768) -> bytes | None:
    try:
        page = reader.pages[it.page - 1]
        name = it.image_name.lstrip("/")
        for im in page.images:
            if im.name.rsplit(".", 1)[0] == name or im.name.startswith(name):
                pil = im.image.convert("RGB")
                pil.thumbnail((max_side, max_side))
                buf = io.BytesIO()
                pil.save(buf, "JPEG", quality=80)
                return buf.getvalue()
    except Exception:  # noqa: BLE001
        return None
    return None
