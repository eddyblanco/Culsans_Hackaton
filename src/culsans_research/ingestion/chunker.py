"""Troceado v3.1 A2: prosa en bloques de 1200 caracteres con solape de 200 (cortes en limite de oracion/parrafo);
tablas en un solo segmento integro hasta 4000 caracteres (si lo exceden se parten por filas)."""

from __future__ import annotations

import re

PROSE_CHUNK = 1200
PROSE_OVERLAP = 200
TABLE_MAX = 4000
_SENT = re.compile(r"(?<=[.!?;:])\s+|\n+")


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(text) if s and s.strip()]


def chunk_prose(text: str, size: int = PROSE_CHUNK, overlap: int = PROSE_OVERLAP) -> list[str]:
    text = text.strip()
    if len(text) <= size:
        return [text] if text else []
    pieces: list[str] = []
    for s in _sentences(text):  # una "oracion" mayor que el bloque se parte duro
        while len(s) > size:
            pieces.append(s[:size])
            s = s[size - overlap:] if size > overlap else s[size:]
        pieces.append(s)
    chunks: list[str] = []
    cur: list[str] = []
    for p in pieces:
        if cur and len(" ".join(cur)) + 1 + len(p) > size:
            chunks.append(" ".join(cur))
            tail: list[str] = []  # solape: las ultimas oraciones hasta 200 caracteres
            n = 0
            for q in reversed(cur):
                if n + len(q) + 1 > overlap:
                    break
                tail.insert(0, q)
                n += len(q) + 1
            cur = tail
        cur.append(p)
    if cur and (not chunks or " ".join(cur) != chunks[-1]):
        chunks.append(" ".join(cur))
    return chunks


def chunk_table(text: str, max_chars: int = TABLE_MAX) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    out: list[str] = []
    cur: list[str] = []
    for line in text.splitlines():
        if cur and len("\n".join(cur)) + len(line) + 1 > max_chars:
            out.append("\n".join(cur))
            cur = []
        cur.append(line[:max_chars])
    if cur:
        out.append("\n".join(cur))
    return out
