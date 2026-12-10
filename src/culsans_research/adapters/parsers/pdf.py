"""Parser de PDF (pypdf, licencia BSD): texto por paginas -> Markdown ligero -> segmentos.

Reconstruccion del texto (v3.1.1):
* se descartan cabeceras/pies repetidos y numeros de pagina;
* se unen los parrafos partidos por el salto de pagina (la pagina termina sin puntuacion final y la siguiente continua);
* se des-guionan los cortes de linea con un vocabulario del propio documento (``repro-`` + ``ducibility``); si la palabra
  unida no aparece en el texto se conserva el guion (compuestos como ``non-functional``);
* las listas numeradas (``1. ...``, ``2. ...``) NO se confunden con encabezados de seccion;
* en Referencias, cada entrada empieza solo donde corresponde (vinculo ``•``/``[n]``/``n.`` secuencial/autor-anio) y las
  continuaciones (incluida una URL/DOI cortada entre lineas o paginas) se pegan a la entrada anterior.
"""

from __future__ import annotations

import io
import re
from collections import Counter
from typing import Any

from culsans_research.domain.schemas import DocumentSegment, RawDocumentInput
from culsans_research.ingestion.segmenter import infer_section, segment_text

MIN_WORDS_PER_PAGE = 150
BULLET_CHARS = "•▪●‣◦■□·"
TERMINAL = ('.', '!', '?', ':', ';', ')', ']', '"', '”', '’')


class ScannedPDFUnsupportedError(RuntimeError):
    """PDF escaneado (< 150 palabras/pagina de texto extraible): se rechaza ANTES de gastar tokens."""


_NUMBERED = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,2})\.?\s+([A-Z][A-Za-z][^.]{1,100})$")
_NUMBERED_START = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,2})\.?\s+[A-Z][A-Za-z]")
_LIST_ITEM = re.compile(r"^(\d{1,2})[.)]\s+\S")
_PLAIN = re.compile(
    r"^(abstract|introduction|related work|background|methods?|methodology|materials and methods|results|"
    r"discussion|conclusions?|limitations|references|bibliography|appendix|acknowledg(?:e)?ments)\s*$", re.IGNORECASE)
_PAGE_NUM = re.compile(r"^(?:page\s*)?\d{1,3}(?:\s*(?:of|/)\s*\d{1,3})?$|^[-–—]\s*\d{1,3}\s*[-–—]$", re.IGNORECASE)
_BRACKET = re.compile(r"^\[\d+\]\s*\S")
_SEQ = re.compile(r"^(\d{1,3})\.\s+\S")
_AUTHOR_START = re.compile(r"^[A-ZÀ-Ý][A-Za-zÀ-ÿ'’\-]+(?: [A-Za-zÀ-ÿ'’\-]+)?,\s+[A-Z]\.")  # solo 'Apellido, I.': evita 'Copenhagen, Denmark'
_ACL_START = re.compile(r"^(?:[A-ZÀ-Ý][\w'’\-\.]+ ){1,3}[A-ZÀ-Ý][\w'’\-]+(?:,| and )\s*(?:[A-ZÀ-Ý][\w'’\-\.]+ ){0,3}[A-ZÀ-Ý]")
_ACL_DONE = re.compile(r"\.\s+(?:19|20)\d{2}[a-z]?\.\s")
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_URL_TAIL = re.compile(r"(?:https?://|www\.|doi\.org/|doi:\s*10\.|10\.\d{4,}/)\S*$", re.IGNORECASE)
_URL_PIECE = re.compile(r"^[\w\-./%?=&#:~+@]+$")


def _is_bullet_char(ch: str) -> bool:
    return ch in BULLET_CHARS or 0xE000 <= ord(ch) <= 0xF8FF or ch == "�"


def normalize_line(raw: str) -> str:
    s = raw.replace(" ", " ").strip()
    if s and _is_bullet_char(s[0]):
        s = "• " + s[1:].lstrip()
    return s


def _heading_level(line: str) -> int | None:
    s = line.strip()
    if _PLAIN.match(s):
        return 2
    m = _NUMBERED.match(s)
    if m and not s.endswith((",", ";")) and len(s.split()) <= 14:
        return 2 + m.group(1).count(".")
    return None


def _running_headers(pages: list[list[str]]) -> set[str]:
    """Lineas que se repiten en >=3 paginas (cabeceras/pies): se descartan."""
    c = Counter(ln for p in pages for ln in set(p) if ln)
    return {ln for ln, n in c.items() if n >= 3 and len(pages) >= 3 and len(ln) > 8 and not ln.isdigit()}


def _drop_page_numbers(lines: list[str]) -> list[str]:
    """Quita numeros de pagina sueltos en las 2 primeras/ultimas lineas no vacias."""
    idx = [i for i, ln in enumerate(lines) if ln]
    edge = set(idx[:2] + idx[-2:])
    return [ln for i, ln in enumerate(lines) if not (i in edge and _PAGE_NUM.match(ln))]


def _continues(prev: str, first: str) -> bool:
    """La pagina siguiente continua el parrafo/entrada (no hay un salto real)."""
    if not prev or not first or first.startswith("• ") or _heading_level(first) or _PLAIN.match(prev):
        return False
    if prev.endswith(("-", "–", "—", "/", ",")):
        return True
    if prev.endswith(TERMINAL):
        return False
    return first[0].islower() or bool(_URL_PIECE.match(first)) or first[0].isdigit()


def _flatten(pages: list[list[str]]) -> list[str]:
    out: list[str] = []
    for lines in pages:
        while lines and not lines[0]:
            lines = lines[1:]
        while lines and not lines[-1]:
            lines = lines[:-1]
        if not lines:
            continue
        if out:
            while out and not out[-1]:
                out.pop()
            if not _continues(out[-1] if out else "", lines[0]):
                out.append("")
        out.extend(lines)
    return out


def _dehyphenate(lines: list[str]) -> list[str]:
    """Une ``palabra-`` + ``continuacion``: quita el guion solo si la palabra unida aparece en el propio texto."""
    vocab = {w.lower() for ln in lines if not ln.endswith("-") for w in re.findall(r"[A-Za-zÀ-ÿ]{3,}", ln)}
    out: list[str] = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        m1 = re.search(r"([A-Za-zÀ-ÿ]+)-$", ln)
        m2 = re.match(r"([a-zà-ÿ]+)", nxt)
        if m1 and m2 and "/" not in ln.split(" ")[-1] and not _URL_TAIL.search(ln):
            fused = (m1.group(1) + m2.group(1)).lower()
            merged = ln[:-1] + nxt if fused in vocab else ln + nxt
            lines = [*lines[: i + 1], *lines[i + 2:]]
            lines[i] = merged
            continue
        out.append(ln)
        i += 1
    return out


def _wrapped_heading(lines: list[str], i: int) -> bool:
    """``2. Titulo largo que sigue`` + ``en la linea siguiente``: numerado, sin puntuacion final, seguido de una linea
    corta (<= 6 palabras, tambien sin punto final) y de un parrafo o linea en blanco."""
    ln = lines[i]
    if not _NUMBERED_START.match(ln) or ln.endswith(TERMINAL + (",", ";")) or len(ln) > 90 or i + 1 >= len(lines):
        return False
    nxt = lines[i + 1]
    return bool(nxt) and len(nxt.split()) <= 6 and not nxt.endswith(TERMINAL) and not _LIST_ITEM.match(nxt) and (
        i + 2 >= len(lines) or not lines[i + 2] or len(lines[i + 2]) > 40) and (i == 0 or not lines[i - 1] or
                                                                              lines[i - 1].endswith(TERMINAL))


def _list_item_indexes(lines: list[str]) -> set[int]:
    """Lineas numeradas que son elementos de una lista (no encabezados de seccion)."""
    nonblank = [i for i, ln in enumerate(lines) if ln]
    pos = {i: k for k, i in enumerate(nonblank)}
    cands = {i: int(_LIST_ITEM.match(lines[i]).group(1)) for i in nonblank if _LIST_ITEM.match(lines[i])}  # type: ignore[union-attr]
    items: set[int] = set()
    for i, n in cands.items():
        k = pos[i]
        before = lines[nonblank[k - 1]] if k > 0 else ""
        # vecino numerado consecutivo a <= 3 lineas no vacias y SIN linea en blanco entre medias: una lista; los encabezados
        # (1. Introduction / 2. Reproducibility...) van separados por parrafos o lineas en blanco
        near = any(abs(pos[j] - k) <= 3 and abs(m - n) == 1 and all(lines[x] for x in range(min(i, j), max(i, j) + 1))
                   for j, m in cands.items() if j != i)
        if before.endswith(":") or near:
            items.add(i)
    return items


_PUBLISHER_TAIL = re.compile(r"^((?:[A-Z][\w&\.]+ ){1,3}(?:Associates|Press|Publishers|Publishing|Inc|Ltd)[\w\.,]*(?: Inc\.)?)\s+([A-Z].+)$")


def split_merged_entry(entry: str) -> list[str]:
    """Una linea del PDF puede cerrar una entrada y abrir la siguiente (``... Curran Associates, Inc. Xin Li and Dan Roth.
    2002. Titulo``): si hay DOS patrones ``. AAAA. `` se parte antes del bloque de autores del segundo."""
    ms = list(_ACL_DONE.finditer(entry))
    if len(ms) < 2:
        return [entry]
    second = ms[1]
    boundary = entry.rfind(". ", 0, second.start())
    if boundary <= ms[0].end() or "," not in entry[boundary:second.start()] and " and " not in entry[boundary:second.start()]:
        return [entry]
    head, tail = entry[: boundary + 1].strip(), entry[boundary + 2:].strip()
    return [head, *split_merged_entry(tail)] if len(tail) > 40 else [entry]


def assemble_references(lines: list[str]) -> list[str]:
    """Une las lineas de la seccion Referencias en entradas completas, una por elemento."""
    ls = [ln for ln in lines if ln]
    if not ls:
        return []
    bullets = sum(ln.startswith("• ") for ln in ls)
    brackets = sum(bool(_BRACKET.match(ln)) for ln in ls)
    seq_ok = 0
    expect = 1
    for ln in ls:
        m = _SEQ.match(ln)
        if m and int(m.group(1)) == expect:
            seq_ok += 1
            expect += 1
    style = ("bullet" if bullets >= max(2, 0.15 * len(ls)) and bullets >= brackets else
             "bracket" if brackets >= 2 else "seq" if seq_ok >= 2 else "author")

    entries: list[str] = []
    expect = 1

    def starts(ln: str, cur: str) -> bool:
        nonlocal expect
        if style == "bullet":
            return ln.startswith("• ")
        if style == "bracket":
            return bool(_BRACKET.match(ln))
        if style == "seq":
            m = _SEQ.match(ln)
            if m and int(m.group(1)) == expect:
                expect += 1
                return True
            return False
        if _AUTHOR_START.match(ln) and (not cur or _YEAR.search(cur)):
            return True
        # estilo ACL/NLP sin marcador: 'Nombre Apellido, Nombre Apellido, and ...' tras una entrada ya completa
        return bool(cur and _ACL_START.match(ln) and cur.endswith(".") and len(cur) > 60 and _ACL_DONE.search(cur))

    cur = ""
    for ln in ls:
        text = ln[2:].strip() if ln.startswith("• ") else ln
        if not cur or starts(ln, cur):
            if cur:
                entries.append(cur)
            cur = text
            continue
        if (_URL_TAIL.search(cur) and (_URL_PIECE.match(text) or cur.endswith(("-", "/", ".", "_")))) or (
                cur.endswith(("-", "–", "—")) and (text[:1].isdigit() or text[:1].islower())):
            cur += text  # URL/DOI o rango de paginas cortados: se pegan sin espacio
        else:
            cur += " " + text
    if cur:
        entries.append(cur)
    flat = [re.sub(r"\s+", " ", e).strip() for e in entries]
    parts = [part for e in flat for part in split_merged_entry(e)]
    # la cola editorial de la entrada anterior ('Curran Associates, Inc.') que quedo al inicio de la siguiente vuelve a su dueña
    for i in range(1, len(parts)):
        m = _PUBLISHER_TAIL.match(parts[i])
        if m and not _YEAR.search(m.group(1)):
            parts[i - 1] = parts[i - 1] + " " + m.group(1)
            parts[i] = m.group(2)
    return parts


def clean_flat(pages: list[str]) -> list[str]:
    """Texto por lineas, sin cabeceras/pies repetidos ni numeros de pagina y con los parrafos unidos entre paginas."""
    norm = [[normalize_line(ln) for ln in p.splitlines()] for p in pages]
    drop = _running_headers(norm)
    return _flatten([_drop_page_numbers([ln for ln in p if ln not in drop]) for p in norm])


def pdf_text_to_markdown(pages: list[str]) -> str:
    flat = clean_flat(pages)
    refs_at = next((i for i in range(len(flat) - 1, -1, -1) if _PLAIN.match(flat[i]) and infer_section(flat[i]) == "references"),
                   len(flat))
    flat = _dehyphenate(flat[:refs_at]) + flat[refs_at:]  # Referencias se reconstruyen aparte (URL/DOI partidos)
    list_items = _list_item_indexes(flat)

    out: list[str] = []
    ref_buf: list[str] = []
    in_refs = False

    def flush_refs() -> None:
        nonlocal ref_buf
        if ref_buf:
            out.extend(["", *assemble_references(ref_buf), ""])
        ref_buf = []

    skip: set[int] = set()
    for i, line in enumerate(flat):
        if i in skip:
            continue
        if in_refs and not (line and _PLAIN.match(line)):
            ref_buf.append(line)
            continue
        if not line:
            out.append("")
            continue
        lvl = None if i in list_items else _heading_level(line)
        if i not in list_items and _wrapped_heading(flat, i):
            line = line + " " + flat[i + 1]  # encabezado largo partido en dos lineas
            skip.add(i + 1)
            lvl = _heading_level(line) or 2 + _NUMBERED_START.match(line).group(1).count(".")  # type: ignore[union-attr]
        if lvl:
            flush_refs()
            in_refs = infer_section(line) == "references"
            out.extend(["", "#" * lvl + " " + line, ""])
            continue
        out.append(line)
    flush_refs()
    return "\n".join(out)


def page_stats(pages: list[str]) -> dict[str, Any]:
    words = [len(p.split()) for p in pages]
    return {"pages": len(pages), "words_per_page": words, "words_total": sum(words),
            "pages_with_text": sum(w >= 20 for w in words), "chars_raw": sum(len(p) for p in pages)}


class PdfParser:
    def __init__(self, min_words_per_page: int = MIN_WORDS_PER_PAGE) -> None:
        self.min_words_per_page = min_words_per_page
        self.last_stats: dict[str, Any] = {}
        self.last_inventory = None  # FigureInventory de la ultima lectura

    def supports(self, raw_format: str, mime_type: str | None) -> bool:
        return raw_format == "pdf" or mime_type == "application/pdf"

    async def parse(self, raw_input: RawDocumentInput, payload: bytes | str) -> list[DocumentSegment]:
        try:
            from pypdf import PdfReader
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("Instale el lector de PDF: pip install -e .[pdf]") from e
        data = payload if isinstance(payload, bytes) else payload.encode("latin-1")
        reader = PdfReader(io.BytesIO(data))
        pages = [(p.extract_text() or "") for p in reader.pages]
        self.last_stats = page_stats(pages)
        # cobertura de texto = caracteres en segmentos / caracteres del texto util (sin cabeceras, pies ni numeros de pagina)
        self.last_stats["chars_total"] = self.last_stats["chars_raw"]
        self.last_stats["chars_raw"] = sum(len(ln) for ln in clean_flat(pages))
        words = self.last_stats["words_total"]
        if not pages or words / len(pages) < self.min_words_per_page:
            raise ScannedPDFUnsupportedError(
                f"El PDF parece escaneado o sin texto extraible ({words / max(1, len(pages)):.0f} palabras/pagina < "
                f"{self.min_words_per_page}). Culsans no hace OCR: aplique OCR previamente (p. ej. ocrmypdf) o aporte la "
                "fuente LaTeX/DOCX/Markdown.")
        segs = segment_text(raw_input.document_id, pdf_text_to_markdown(pages))
        # inventario de tablas/graficos/imagenes: lo descartado no genera segmentos; tablas y pies relevantes si
        from culsans_research.ingestion.figures import figure_segments, safe_analyze

        self.last_inventory, _frags = safe_analyze(data)
        segs += figure_segments(self.last_inventory, raw_input.document_id, len(segs))
        self.last_stats["figures"] = self.last_inventory.summary()
        self.last_stats["chars_in_segments"] = sum(len(s.text) for s in segs if s.metadata.get("figure_id") is None)
        return segs


__all__ = ["PdfParser", "ScannedPDFUnsupportedError", "assemble_references", "page_stats", "pdf_text_to_markdown"]
