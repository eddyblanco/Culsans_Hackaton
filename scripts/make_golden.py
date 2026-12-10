"""Genera un documento golden: copia de un Markdown/texto limpio con 3 perturbaciones sembradas + manifest JSON.

    python scripts/make_golden.py paper_limpio.md --out data/golden
    python scripts/make_golden.py paper_limpio.md --retracted-doi 10.1016/S0140-6736(97)11096-0
    python scripts/make_golden.py paper_limpio.md --fetch-retracted    # toma una retractacion real de Crossref

Es reproducible: mismas entradas -> mismas salidas (sin azar). No descarga documentos: solo, con --fetch-retracted,
consulta metadatos de UNA obra retractada en Crossref (update-type:retraction, base de Retraction Watch).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from culsans_research.evaluation.golden import DEFAULT_RETRACTED, GoldenError, perturb_document


async def fetch_retracted_from_crossref(http) -> dict:
    """Primera nota de retractacion de Crossref -> metadatos de la obra retractada (update-to)."""
    d = await http.get_json("https://api.crossref.org/works", {"filter": "update-type:retraction", "rows": 1,
                                                                 "select": "DOI,update-to"})
    note = (((d or {}).get("message") or {}).get("items") or [{}])[0]
    doi = ((note.get("update-to") or [{}])[0]).get("DOI")
    if not doi:
        raise GoldenError("Crossref no devolvio ninguna retractacion")
    w = (await http.get_json(f"https://api.crossref.org/works/{doi}") or {}).get("message", {})
    return {"doi": doi, "title": (w.get("title") or [doi])[0],
            "authors": [f"{a.get('family', '')}, {a.get('given', '')}" for a in (w.get("author") or [])][:3] or ["Anon."],
            "year": ((w.get("issued") or {}).get("date-parts") or [[2000]])[0][0],
            "venue": (w.get("container-title") or [""])[0]}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("document", type=Path)
    p.add_argument("--out", type=Path, default=Path("data/golden"))
    p.add_argument("--retracted-doi")
    p.add_argument("--fetch-retracted", action="store_true")
    a = p.parse_args(argv)
    if a.document.suffix.lower() == ".pdf":  # editar el PDF es inviable: se siembra sobre el texto extraido (Markdown)
        from culsans_research.evaluation.golden import pdf_to_markdown

        text = pdf_to_markdown(a.document.read_bytes())
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / f"{a.document.stem}_clean.md").write_text(text, encoding="utf-8")
    else:
        text = a.document.read_text(encoding="utf-8")
    work = dict(DEFAULT_RETRACTED)
    if a.fetch_retracted:
        from culsans_research.adapters.http import CachedHttp

        async def go():
            h = CachedHttp()
            try:
                return await fetch_retracted_from_crossref(h)
            finally:
                await h.aclose()

        work = asyncio.run(go())
    elif a.retracted_doi:
        work = {**work, "doi": a.retracted_doi}
    try:
        perturbed, manifest = perturb_document(text, work, name=a.document.name)
    except GoldenError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    a.out.mkdir(parents=True, exist_ok=True)
    out_md = a.out / f"{a.document.stem}_perturbed.md" if a.document.suffix.lower() == ".pdf" else a.out / f"{a.document.stem}_golden.md"
    out_md.write_text(perturbed, encoding="utf-8")
    out_json = a.out / f"{a.document.stem}_golden_manifest.json"
    out_json.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{out_md}\n{out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
