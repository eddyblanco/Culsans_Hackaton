"""Demo de Culsans de punta a punta con LLM y fuentes SIMULADOS (sin red, sin API key).

Uso (desde la raiz del repo, con el venv activo):
    python examples/run_demo.py            # resumen legible
    python examples/run_demo.py --trace    # ademas imprime el DAG de trazabilidad
    python examples/run_demo.py --json salida.json   # guarda el dictamen completo

El documento de ejemplo contiene fallos plantados a proposito (ver DOC en tests/integration/fakes.py):
N=120 en el resumen vs N=200 en la tabla, una cita inexistente, una retractada y una mal atribuida.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))          # para importar tests.integration.fakes
sys.path.insert(0, str(ROOT / "src"))  # por si no se hizo pip install -e

from tests.integration.fakes import DOC
from tests.integration.test_full_cycle import make_engine

from culsans_research.adapters.llm.mock import HashEmbedder


def print_report(verdict, tracer, show_trace: bool = False, state=None) -> None:
    """Mismo formato que el informe runs/<run_id>_report.md (ver culsans_research.reporting)."""
    from culsans_research.reporting import print_report as _print

    _print(verdict, tracer, show_trace, state)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", action="store_true", help="imprime los eventos de trazabilidad")
    ap.add_argument("--json", metavar="ARCHIVO", help="guarda el ScientificVerdict como JSON")
    args = ap.parse_args()

    state, verdict, tracer = asyncio.run(make_engine(embedder=HashEmbedder(baseline=1.0)).run(DOC, "paper.md", "markdown", run_id="demo"))
    print_report(verdict, tracer, args.trace, state)
    if args.json:
        Path(args.json).write_text(verdict.model_dump_json(indent=2), encoding="utf-8")
        print("Dictamen guardado en", args.json)


if __name__ == "__main__":
    main()
