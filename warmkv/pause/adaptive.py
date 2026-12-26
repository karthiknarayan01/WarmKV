"""Approach 5: pick the cheapest of the other approaches for each agent."""

import time
from collections.abc import Callable
from dataclasses import dataclass

from warmkv.config import EngineConfig
from warmkv.kv.allocator import BlockAllocator
from warmkv.kv.paged import PagedKVCache
from warmkv.pause.approach import PauseApproach
from warmkv.pause.compress import CompressedStash, CompressInMemory
from warmkv.pause.costs import PauseCosts
from warmkv.pause.session import PausedSession
from warmkv.pause.ssd import SaveToSsd

# Treat "right now" as a very short time so that we never divide by zero.
SHORTEST_PAUSE = 0.01


@dataclass(frozen=True)
class Option:
    """One thing we could do with one agent.

    delay: how many seconds later the agent will continue because of this.
    blocks_freed: how many blocks others can use until then.
    seconds_free: how long they can use them.
    """

    run: Callable[[PausedSession], None]
    session: PausedSession
    delay: float
    blocks_freed: int
    seconds_free: float

    @property
    def price(self) -> float:
        """Delay per block and second. We want a lot of memory for little waiting."""
        return self.delay / (self.blocks_freed * max(self.seconds_free, SHORTEST_PAUSE))


class Adaptive(PauseApproach):
    """Compares all options for all agents and takes the best deal until there is room."""

    def __init__(
        self,
        config: EngineConfig,
        cache: PagedKVCache,
        allocator: BlockAllocator,
        costs: PauseCosts,
    ):
        super().__init__(config, cache, allocator, costs)
        self._compress = CompressInMemory(config, cache, allocator, costs)
        self._ssd = SaveToSsd(config, cache, allocator, costs)

    def make_room(self, sessions: list[PausedSession], num_blocks: int) -> None:
        while self._allocator.num_available < num_blocks:
            options = [option for session in sessions for option in self._options(session)]
            if not options:
                return
            best = min(options, key=lambda option: option.price)
            best.run(best.session)

    def move_out(self, session: PausedSession) -> None:
        """Take the best option for this agent."""
        options = self._options(session)
        if options:
            min(options, key=lambda option: option.price).run(session)

    def _options(self, session: PausedSession) -> list[Option]:
        is_compressed = isinstance(session.stash, CompressedStash)
        if session.stash and not is_compressed:
            return []  # On disk already. There is no memory left to free.

        if is_compressed:
            num_blocks = len(session.stash.blocks)
            num_tokens = len(session.tokens) - session.first_stashed_token
        else:
            num_shared = self.count_shared_blocks(session)
            num_blocks = len(session.blocks) - num_shared
            num_tokens = len(session.tokens) - num_shared * self._cache.block_size
        if num_blocks == 0:
            return []

        num_bytes = num_tokens * self._cache.bytes_per_token
        seconds_free = self._costs.seconds_until_return(session, time.monotonic())

        def option(run, delay: float, blocks_freed: int) -> Option:
            return Option(run, session, delay, blocks_freed, seconds_free)

        options = [option(self.drop, self._costs.seconds_to_read_again(num_tokens), num_blocks)]
        if num_bytes <= self._config.ssd_limit_gb * 1e9:
            # If the agent returns before the file is written then it has to wait for that too.
            unfinished_write = max(0.0, self._costs.seconds_to_save(num_bytes) - seconds_free)
            delay = unfinished_write + self._costs.seconds_to_load(num_bytes)
            options.append(option(self._save_to_ssd, delay, num_blocks))
        blocks_saved = num_blocks - self._compress.blocks_after(num_tokens)
        if self._config.adaptive_may_compress and not is_compressed and blocks_saved > 0:
            delay = self._costs.seconds_to_unpack(num_bytes)
            options.append(option(self._compress.move_out, delay, blocks_saved))
        return options

    def _save_to_ssd(self, session: PausedSession) -> None:
        if session.stash is None:
            self._ssd.move_out(session)
            return
        snapshot = session.stash.load()
        session.stash.discard()
        session.stash = self._ssd.save(snapshot)
