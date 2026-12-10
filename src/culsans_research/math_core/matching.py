"""Similitud bibliografica para resolver referencias (anti-citas-fantasma)."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from difflib import SequenceMatcher

AUTO_RESOLVE = 0.88
GHOST_BELOW = 0.65


def normalize_text(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()


def token_set_ratio(a: str, b: str) -> float:
    """Variante de fuzzywuzzy token_set_ratio en [0, 1], sin dependencias externas."""
    ta, tb = set(normalize_text(a).split()), set(normalize_text(b).split())
    if not ta or not tb:
        return 0.0
    inter = " ".join(sorted(ta & tb))
    sa = (inter + " " + " ".join(sorted(ta - tb))).strip()
    sb = (inter + " " + " ".join(sorted(tb - ta))).strip()
    cands = [SequenceMatcher(None, x, y).ratio() for x, y in ((inter, sa), (inter, sb), (sa, sb)) if x and y]
    return max(cands) if cands else 0.0


def surname_jaccard(authors_a: Sequence[str], authors_b: Sequence[str]) -> float:
    def surnames(authors: Sequence[str]) -> set[str]:
        out = set()
        for raw in authors:
            # "Apellido, N." -> apellido antes de la coma; "Nombre Apellido" -> ultimo token
            head = raw.split(",")[0] if "," in raw else raw
            toks = normalize_text(head).split()
            if toks:
                out.add(toks[0] if "," in raw else toks[-1])
        return out

    sa, sb = surnames(authors_a), surnames(authors_b)
    if not sa and not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def reference_match_score(
    title_a: str | None, authors_a: Sequence[str], year_a: int | None,
    title_b: str | None, authors_b: Sequence[str], year_b: int | None,
) -> float:
    """S = 0.65 TokenSetRatio(titulo) + 0.25 Jaccard(apellidos) + 0.10 1[|dAnio|<=1]."""
    t = token_set_ratio(title_a or "", title_b or "")
    j = surname_jaccard(authors_a, authors_b)
    y = 1.0 if year_a is not None and year_b is not None and abs(year_a - year_b) <= 1 else 0.0
    return 0.65 * t + 0.25 * j + 0.10 * y
