"""BanditPolicyPort: contrato intercambiable entre Thompson Sampling (descontado/contextual) y UCB1."""

from collections.abc import Mapping, Sequence
from typing import Any, Protocol


class BanditPolicyPort(Protocol):
    @property
    def algorithm(self) -> str: ...

    def select_arm(
        self, available_sources: Sequence[str], context: Mapping[str, Any]
    ) -> tuple[str, dict[str, float]]: ...

    def update(self, source_id: str, reward: float, context: Mapping[str, Any]) -> None: ...
