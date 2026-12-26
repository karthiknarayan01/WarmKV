"""An agent that is waiting for a tool to finish."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from warmkv.kv.snapshot import KVSnapshot


class KVStash(ABC):
    """Keys and values that were moved out of their normal blocks."""

    def start_loading(self) -> None:  # noqa: B027
        """Begin to bring the data back. Does nothing if it is already here."""

    def is_ready(self) -> bool:
        """True once `load` can return without waiting."""
        return True

    @abstractmethod
    def load(self) -> KVSnapshot | None:
        """Return the data in its normal form. Returns None if it was lost."""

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
    is_back: true once the agent's next request is here. It may still have to wait.
    """

    session_id: str
    tokens: list[int]
    blocks: list[int]
    paused_at: float
    tool_name: str | None = None
    stash: KVStash | None = None
    first_stashed_token: int = 0
    is_back: bool = False
