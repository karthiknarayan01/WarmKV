"""The interface that every way of handling paused agents follows."""

from abc import ABC, abstractmethod

from warmkv.config import EngineConfig
from warmkv.kv.allocator import BlockAllocator
from warmkv.kv.paged import PagedKVCache
from warmkv.kv.snapshot import KVSnapshot
from warmkv.pause.costs import PauseCosts
from warmkv.pause.session import PausedSession


class PauseApproach(ABC):
    """Decides what to do with the KV cache of agents that wait for a tool.

    Nothing has to happen while there is free memory. So by default a paused agent keeps
    its blocks. `make_room` is called once a running request needs them.
    """

    def __init__(
        self,
        config: EngineConfig,
        cache: PagedKVCache,
        allocator: BlockAllocator,
        costs: PauseCosts,
    ):
        self._config = config
        self._cache = cache
        self._allocator = allocator
        self._costs = costs

    def make_room(self, sessions: list[PausedSession], num_blocks: int) -> None:
        """Try to make `num_blocks` blocks available.

        The oldest pause goes first. Agents that are back and only wait for their turn go last.
        """
        for session in sorted(sessions, key=lambda s: (s.is_back, s.paused_at)):
            if self._allocator.num_available >= num_blocks:
                return
            self.move_out(session)

    @abstractmethod
    def move_out(self, session: PausedSession) -> None:
        """Free as many of the session's blocks as this approach can."""

    def drop(self, session: PausedSession) -> None:
        """Give up everything this session has. The model will read its history again."""
        self._allocator.release(session.blocks)
        if session.stash:
            session.stash.discard()
        session.blocks, session.tokens, session.stash = [], [], None

    def take_private_blocks(self, session: PausedSession) -> KVSnapshot | None:
        """Copy out the part that only this session uses and free its blocks.

        Agents often share a system prompt. Moving a shared block frees nothing because the
        others still need it. So shared blocks stay where they are.
        """
        num_shared = self.count_shared_blocks(session)
        if num_shared == len(session.blocks):
            return None

        start = num_shared * self._cache.block_size
        snapshot = self._cache.copy_out(session.blocks, start, len(session.tokens))
        self._allocator.release(session.blocks[num_shared:])
        session.blocks = session.blocks[:num_shared]
        session.first_stashed_token = start
        return snapshot

    def count_shared_blocks(self, session: PausedSession) -> int:
        """Shared blocks are always at the start because agents share the start of a prompt."""
        count = 0
        while count < len(session.blocks) and self._allocator.is_shared(session.blocks[count]):
            count += 1
        return count

    def on_pause(self, session: PausedSession) -> None:  # noqa: B027
        """Called once when an agent pauses."""
