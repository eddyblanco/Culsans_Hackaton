import asyncio
import time

from culsans_research.adapters.sources import cited_work
from culsans_research.adapters.sources.cited_work import CascadeCitedWorkProvider


class _Http:
    async def get_bytes(self, url, timeout=None, max_bytes=None):
        return b"%PDF-fake"


async def test_slow_pdf_parsing_does_not_block_the_event_loop_or_its_deadline(monkeypatch):
    monkeypatch.setattr(cited_work, "pdf_bytes_to_text", lambda data: (time.sleep(1.5), "texto")[1])
    prov = CascadeCitedWorkProvider(http=_Http(), email="x@y.z")
    t0 = time.monotonic()
    try:
        await asyncio.wait_for(prov._pdf_text("http://x/y.pdf"), 0.3)  # con el parser en el bucle, esto tardaria 1.5 s
    except TimeoutError:
        pass
    assert time.monotonic() - t0 < 1.0
