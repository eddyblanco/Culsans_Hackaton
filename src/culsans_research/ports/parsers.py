"""DocumentParserPort."""

from typing import Protocol

from culsans_research.domain.schemas import DocumentSegment, RawDocumentInput


class DocumentParserPort(Protocol):
    def supports(self, raw_format: str, mime_type: str | None) -> bool: ...

    async def parse(self, raw_input: RawDocumentInput, payload: bytes | str) -> list[DocumentSegment]: ...
