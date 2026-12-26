"""An agent that is waiting for a tool to finish."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from warmkv.kv.snapshot import KVSnapshot


class KVStash(ABC):
    """Keys and values that were moved out of their normal blocks."""

    @abstractmethod
    def load(self) -> KVSnapshot:
        """Return the data in its normal form."""

    @abstractmethod
    def discard(self) -> None:
        """Free the space it uses."""


@dataclass(eq=False)
class PausedSession:
    """
    tokens: every token whose keys and values we have.
    blocks: the pool blocks that hold them. These start at the first token.
    stash: holds the tokens that are no longer in `blocks`.
    first_stashed_token: where the stash begins.
    """

    session_id: str
    tokens: list[int]
    blocks: list[int]
    paused_at: float
    tool_name: str | None = None
    stash: KVStash | None = None
    first_stashed_token: int = 0
