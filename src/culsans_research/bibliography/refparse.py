"""Parseo robusto de entradas bibliograficas (v3.1.3): APA, ACL/NLP, IEEE y Vancouver, y des-guionado de titulos.

Estilos reconocidos (se decide por la forma del texto, no por el documento):
  * APA:        ``Smith, J., Lee, K. (2021). Titulo. Revista, 3(1).``
  * ACL/NLP:    ``Nombre Apellido, Nombre Apellido, and Nombre Apellido. 2012. Titulo. In Proceedings of ...``
  * IEEE:       ``J. Smith and K. Lee, "Titulo," in Proc. X, 2021.``
  * Vancouver:  ``Jasny BR, Chin G. Titulo. Revista. 2011;334:1225.`` (apellido + iniciales sin puntos)
Los autores se devuelven SEPARADOS (nunca la lista entera en un solo elemento).
"""

from __future__ import annotations

import re
from collections.abc import Iterable

_DOI = re.compile(r"10\.\d{4,9}/[^\s\"<>]+[^\s\"<>.,;)]", re.IGNORECASE)
_ARXIV = re.compile(r"arxiv[:\s]*(\d{4}\.\d{4,5})", re.IGNORECASE)
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_MARK = re.compile(r"^\s*(\[(\d+)\]|(\d+)\.)\s*")
_APA_YEAR = re.compile(r"\(((?:19|20)\d{2})[a-z]?\)")
_ACL_YEAR = re.compile(r"\.\s+((?:19|20)\d{2})[a-z]?\.\s+")
_QUOTED = re.compile(r"[\"“]([^\"”]{8,}?)[,.]?[\"”]")
_VENUE_START = re.compile(
    r"\.\s+(?=(?:In\s|Proceedings|Proc\.|Journal|Transactions|arXiv|CoRR|Technical|Ph\.?D|Master|Book|Annual|Advances|"
    r"Conference|Workshop|IEEE|ACM|Nature|Science|[A-Z][A-Za-z]+\s+\d+\())")
_SPLIT_FULLNAMES = re.compile(r",\s*(?:and\s+|&\s*)?|\s+and\s+|\s*&\s*|;\s*")
_APA_SPLIT = re.compile(r"(?<=\.),\s*(?:and\s+|&\s*)?|;\s*|\s+and\s+|\s*&\s*")
_INITIALS = re.compile(r"^[A-Z]{1,3}$")
_VANCOUVER = re.compile(r"^((?:[A-Z][A-Za-zÀ-ÿ'\-]+ [A-Z]{1,3}(?:,\s*)?)+)\.\s+(.+?)\.\s+")


def hyphen_vocabulary(texts: Iterable[str]) -> set[str]:
    """Palabras (minusculas) que aparecen sin guion de corte de linea en el documento."""
    vocab: set[str] = set()
    for t in texts:
        for w in re.findall(r"[A-Za-zÀ-ÿ]{3,}", t):
            vocab.add(w.lower())
    return vocab


def dehyphenate(text: str, vocab: set[str]) -> str:
    """``Un-supervised`` -> ``Unsupervised``, ``Gonzalez- Agirre`` -> ``Gonzalez-Agirre``.

    Se elimina el guion solo si la palabra unida existe en el vocabulario del documento y la segunda parte empieza en
    minuscula (``Self-Consistency``, ``Multi-Genre`` y los compuestos cuya union no aparece se conservan)."""
    text = re.sub(r"(?<=[A-Za-zÀ-ÿ])-\s+(?=[A-ZÀ-Ý])", "-", text)  # 'Gonzalez- Agirre' -> 'Gonzalez-Agirre'

    def fix(m: re.Match[str]) -> str:
        a, b = m.group(1), m.group(2)
        joined = (a + b).lower()
        if joined in vocab and len(a) >= 2 and len(b) >= 2:
            return a + b
        return m.group(0)

    return re.sub(r"\b([A-Za-zÀ-ÿ]{2,})-([a-zà-ÿ]{2,})\b", fix, text)


def _clean_names(parts: list[str]) -> list[str]:
    out = []
    for p in parts:
        p = p.strip(" ,;")
        if p.endswith(".") and not re.search(r"(?:^|[\s,.])[A-Z]\.$", p):  # conserva el punto de una inicial ('Smith, J.')
            p = p.rstrip(".")
        if p and p.lower() not in ("et al", "et al.", "and", "others"):
            out.append(p)
    return out


def split_authors(s: str) -> list[str]:
    """Separa la cadena de autores sin importar el estilo."""
    s = re.sub(r"\bet al\.?", "", s).strip(" ,;")  # se conserva el punto final: 'Smith, J.' es APA
    if not s.strip(" ."):
        return []
    # APA con iniciales: 'Smith, J., Lee, K.' o 'Smith, J. and Lee, K.'
    if re.match(r"^[A-Z][A-Za-zÀ-ÿ'\-]+(?: [A-Z][a-zà-ÿ]+)?,\s*(?:[A-Z]\.\s*)+", s):
        return _clean_names(_APA_SPLIT.split(s))
    # Vancouver: 'Jasny BR, Chin G, Chong L'
    s = s.strip(" .")
    s = s.strip(" .")
    parts = [p.strip() for p in re.split(r",\s*(?:and\s+)?", s)]
    if len(parts) >= 2 and all(len(p.split()) == 2 and _INITIALS.match(p.split()[-1]) for p in parts if p):
        return _clean_names(parts)
    # ACL/IEEE: nombres completos o 'J. Smith' separados por comas / 'and' / '&'
    return _clean_names(_SPLIT_FULLNAMES.split(s))


def _title_from(after: str) -> str | None:
    after = after.lstrip(" ).,:")
    m = _VENUE_START.search(after)
    title = after[: m.start()] if m else re.split(r"\.\s", after, maxsplit=1)[0]
    title = title.strip(" .")
    return title or None


def parse_reference(raw: str, vocab: set[str] | None = None) -> dict:
    text = raw.strip()
    marker = None
    m = _MARK.match(text)
    if m:
        marker = f"[{m.group(2) or m.group(3)}]"
        text = text[m.end():]
    if vocab:
        text = dehyphenate(text, vocab)
    doi = _DOI.search(text)
    arx = _ARXIV.search(text)
    ident = doi.group(0) if doi else (f"arXiv:{arx.group(1)}" if arx else None)

    year: int | None = None
    authors: list[str] = []
    title: str | None = None
    quoted = _QUOTED.search(text)
    apa = _APA_YEAR.search(text)
    acl = _ACL_YEAR.search(text)
    if quoted and not apa:  # IEEE: autores antes del titulo entre comillas
        authors = split_authors(text[: quoted.start()])
        title = quoted.group(1).strip(" ,.")
        ys = list(_YEAR.finditer(text))  # IEEE: el anio suele ir al final
        year = int(ys[-1].group(0)) if ys else None
    elif apa:  # APA: autores antes de '(AAAA)'
        year = int(apa.group(1))
        authors = split_authors(text[: apa.start()])
        qt = _QUOTED.search(text[apa.end():])
        title = qt.group(1) if qt else _title_from(text[apa.end():])
    elif acl and acl.start() > 8:  # ACL/NLP: 'Autores. AAAA. Titulo. In ...'
        year = int(acl.group(1))
        authors = split_authors(text[: acl.start()])
        title = _title_from(text[acl.end():])
    elif van := _VANCOUVER.match(text):  # Vancouver: 'Apellido IN, Apellido IN. Titulo. Revista. AAAA;vol:pag'
        authors = split_authors(van.group(1))
        title = van.group(2).strip(" .")
        ys = list(_YEAR.finditer(text[van.end():]))
        year = int(ys[0].group(0)) if ys else None
    else:
        ym = _YEAR.search(text)
        if ym:
            year = int(ym.group(0))
            authors = split_authors(text[: ym.start()].strip(" ,.("))
            title = _title_from(text[ym.end():])
    return {"marker": marker, "doi": ident, "year": year, "authors": authors, "title": title or None}


def surname_of(author: str) -> str:
    """Apellido de un autor en cualquiera de los estilos ('Smith, J.', 'Eneko Agirre', 'J. Smith', 'Jasny BR')."""
    a = author.strip()
    if "," in a:
        return a.split(",")[0].strip()
    toks = a.split()
    if len(toks) >= 2 and _INITIALS.match(toks[-1]):  # Vancouver 'Jasny BR'
        return toks[0]
    return toks[-1] if toks else a
