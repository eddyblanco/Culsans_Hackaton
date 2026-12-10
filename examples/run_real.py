"""Atajo historico: equivale a ``culsans audit <archivo>`` (ver culsans_research.cli).

    python examples/run_real.py data/samples/2012.13427.pdf --trace
    python examples/run_real.py paper.pdf --allow-external-llm --max-steps 8
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from culsans_research.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["audit", *sys.argv[1:]]))
