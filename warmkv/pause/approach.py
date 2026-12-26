"""The interface that every way of handling paused agents follows."""

from abc import ABC, abstractmethod

from warmkv.config import EngineConfig
from warmkv.kv.allocator import BlockAllocator
from warmkv.kv.paged import PagedKVCache
from warmkv.pause.session import PausedSession


class PauseApproach(ABC):
    """Decides what to do with the KV cache of agents that wait for a tool.

    Nothing has to happen while there is free memory. So by default a paused agent keeps
    its blocks. `make_room` is called once a running request needs them.
    """

    def __init__(self, config: EngineConfig, cache: PagedKVCache, allocator: BlockAllocator):
        self._config = config
        self._cache = cache
        self._allocator = allocator

    def make_room(self, sessions: list[PausedSession], num_blocks: int) -> None:
        """Try to make `num_blocks` blocks available. The oldest pause goes first."""
        for session in sorted(sessions, key=lambda s: s.paused_at):
            if self._allocator.num_available >= num_blocks:
                return
            self.move_out(session)

    @abstractmethod
    def move_out(self, session: PausedSession) -> None:
        """Free as many of the session's blocks as this approach can."""

    def on_pause(self, session: PausedSession) -> None:  # noqa: B027
        """Called once when an agent pauses."""
