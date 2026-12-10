"""Compara el parseo de referencias (autores separados, titulos, citas autor-anio enlazables) con y sin la v3.1.3.

    python scripts/diagnose_refs.py data/samples/D19-1410_sentence-bert.pdf [--old ruta/old_extractor.py]
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import logging
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
logging.getLogger("pypdf").setLevel(logging.ERROR)

from culsans_research.adapters.parsers.pdf import PdfParser
from culsans_research.bibliography import extractor as new_mod
from culsans_research.bibliography.refparse import surname_of
from culsans_research.domain.schemas import RawDocumentInput
from culsans_research.domain.state import ResearchRunState
from culsans_research.tracing import TraceRecorder

CITE = re.compile(r"([A-Z][A-Za-z'\-]+)(?: et al\.?| and [A-Z][a-z]+)?,? \(?((?:19|20)\d{2})")


def run(mod, segs, doc):
    tr = TraceRecorder("r")
    with tr.span("ingestion", "root", "read"):
        pass
    st = ResearchRunState(run_id="r", document=doc)
    st.segments = {s.segment_id: s for s in segs}
    st.last_stage_event_id = tr.last_event_id
    mod.ReferenceExtractor(tr).extract(st)
    refs = list(st.references.values())
    body = " ".join(s.text for s in segs if s.content_type == "prose")
    cites = {(m.group(1).lower(), m.group(2)) for m in CITE.finditer(body)}
    keys = {(surname_of(r.parsed_authors[0]).lower(), str(r.parsed_year)) for r in refs if r.parsed_authors and r.parsed_year}
    sep = sum(1 for r in refs if r.parsed_authors and all(len(a) <= 45 and " and " not in a for a in r.parsed_authors))
    multi = sum(1 for r in refs if len(r.parsed_authors) >= 2)
    art = sum(1 for r in refs if r.parsed_title and re.search(r"\b[A-Za-z]{2,}-[a-z]{2,}\b", r.parsed_title) and
              re.search(r"\b(?:Un|Ar|Cor|Tex|Mono|Proceed|Pre|Cross|Sen)-[a-z]+", r.parsed_title))
    ok = sum(1 for r in refs if r.parsed_authors and r.parsed_year and r.parsed_title)
    return {"referencias": len(refs), "con_autor_anio_titulo": ok, "autores_bien_separados": sep, "con_2_o_mas_autores": multi,
            "titulos_con_guion_de_corte": art, "citas_autor_anio_en_texto": len(cites), "citas_enlazables_a_una_referencia": len(cites & keys)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--old", type=Path, help="extractor anterior (git show <commit>:src/culsans_research/bibliography/extractor.py)")
    a = ap.parse_args()
    doc = RawDocumentInput(run_id="r", source_uri_or_filename=a.pdf.name, raw_format="pdf", content_hash="h")
    segs = asyncio.run(PdfParser().parse(doc, a.pdf.read_bytes()))
    if a.old:
        spec = importlib.util.spec_from_file_location("old_extractor", a.old)
        old = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
        spec.loader.exec_module(old)  # type: ignore[union-attr]
        print("ANTES  :", run(old, segs, doc))
    print("DESPUES:", run(new_mod, segs, doc))


if __name__ == "__main__":
    main()
