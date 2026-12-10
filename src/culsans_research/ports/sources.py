"""RetrievalSourcePort y puertos de consulta bibliografica."""

from dataclasses import dataclass, field
from typing import Any, Protocol

from culsans_research.domain.enums import OriginScope
from culsans_research.math_core.credibility import SourceMetadata


@dataclass
class Candidate:
    """Candidato devuelto por una fuente. DESVIACION del doc (que devuelve EvidenceItem): el EvidenceItem
    necesita run_id/step/created_by_event_id que solo conoce el agente, asi que la fuente devuelve esto."""

    locator: str
    content: str
    origin_scope: OriginScope
    supporting_segment_ids: list[str] = field(default_factory=list)
    metadata: SourceMetadata = field(default_factory=SourceMetadata)
    extra: dict[str, Any] = field(default_factory=dict)
    document_key: str | None = None  # DOI/ID canonico o URL base del documento fuente (independencia D-S)


class RetrievalSourcePort(Protocol):
    @property
    def source_id(self) -> str: ...

    async def fetch_candidates(self, query: str, filters: dict[str, Any], top_k: int = 30) -> list[Candidate]: ...


@dataclass
class WorkMetadata:
    """Metadatos de una obra resuelta en Crossref/OpenAlex/Semantic Scholar."""

    canonical_id: str
    title: str
    authors: list[str]
    year: int | None
    integrity: str = "clean"  # clean | retracted | expression_of_concern | erratum_present
    retraction_details: str | None = None


class BibliographicLookupPort(Protocol):
    async def by_identifier(self, doi_or_id: str) -> WorkMetadata | None: ...

    async def search(self, title: str, first_author: str | None, year: int | None) -> list[WorkMetadata]: ...


@dataclass
class CitedPassages:
    access_level: str  # full_text | abstract_only | metadata_only | unavailable
    passages: list[str]


class CitedWorkProviderPort(Protocol):
    async def passages_for(self, canonical_id: str, query: str, top_k: int = 3) -> CitedPassages: ...
