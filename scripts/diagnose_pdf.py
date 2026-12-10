"""Diagnostico de carga de un PDF: texto extraido, segmentos, listas, referencias bien formadas.

    python scripts/diagnose_pdf.py data/samples/2012.13427.pdf [--refs]
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
logging.getLogger("pypdf").setLevel(logging.ERROR)

from pypdf import PdfReader

from culsans_research.adapters.parsers.pdf import pdf_text_to_markdown
from culsans_research.bibliography.extractor import parse_reference
from culsans_research.ingestion.segmenter import segment_text

LIST_PROBES = ("Same Team, Same Experimental Setup", "Different Team, Same Experimental Setup", "Different Team, Different Experimental Setup",
               "Publication + Code", "Full Replication", "Keep track of how every result was produced", "Avoid Manual Data Manipulation")


def well_formed(raw: str) -> bool:
    p = parse_reference(raw)  # estricto: autor + anio + titulo (un DOI suelto de una continuacion NO basta)
    return bool(p["authors"] and p["year"] and p["title"])


def diagnose(path: Path) -> dict:
    reader = PdfReader(str(path))
    pages = [(p.extract_text() or "") for p in reader.pages]
    words = [len(p.split()) for p in pages]
    md = pdf_text_to_markdown(pages)
    segs = segment_text("d", md)
    body = "\n".join(s.text for s in segs if s.content_type != "reference_entry")
    refs = [s.text for s in segs if s.content_type == "reference_entry"]
    return {
        "pages": len(pages), "pages_with_text": sum(w > 50 for w in words), "words_per_page": words,
        "chars_raw": sum(len(p) for p in pages), "chars_in_segments": sum(len(s.text) for s in segs),
        "segments": len(segs), "by_type": {t: sum(s.content_type == t for s in segs) for t in {s.content_type for s in segs}},
        "list_items_present_in_body": {k: (k in body) for k in LIST_PROBES},
        "headings_in_markdown": len(re.findall(r"(?m)^#{1,6} ", md)),
        "references": len(refs), "references_well_formed": sum(well_formed(r) for r in refs),
        "references_raw": refs,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--refs", action="store_true")
    a = ap.parse_args()
    d = diagnose(a.pdf)
    raw = d.pop("references_raw")
    print(json.dumps(d, indent=1, ensure_ascii=False))
    if a.refs:
        for i, r in enumerate(raw, 1):
            print(f"{i:>2} {'OK ' if well_formed(r) else 'MAL'} {r}")
