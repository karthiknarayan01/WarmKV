"""Keeps track of paused agents from the moment they pause until they come back."""

import enum
import time

from warmkv.kv.allocator import BlockAllocator, blocks_needed
from warmkv.kv.paged import PagedKVCache
from warmkv.kv.snapshot import KVSnapshot
from warmkv.pause.approach import PauseApproach
from warmkv.pause.costs import PauseCosts
from warmkv.pause.session import InMemoryStash, PausedSession
from warmkv.sequence import Sequence


class ResumeResult(enum.Enum):
    READY = "ready"
    STILL_LOADING = "still loading"
    NO_ROOM = "no room"


class PausedSessions:
    def __init__(
        self,
        approach: PauseApproach,
        cache: PagedKVCache,
        allocator: BlockAllocator,
        costs: PauseCosts,
    ):
        self._approach = approach
        self._costs = costs
        self._cache = cache
        self._allocator = allocator
        self._sessions: dict[str, PausedSession] = {}

    def __len__(self) -> int:
        return len(self._sessions)

    def pause(self, sequence: Sequence) -> None:
        """Take over the blocks of a finished request that belongs to an agent."""
        self.forget(sequence.session_id)
        num_used = blocks_needed(sequence.num_computed, self._cache.block_size)
        self._allocator.release(sequence.blocks[num_used:])
        session = PausedSession(
            session_id=sequence.session_id,
            tokens=sequence.tokens[: sequence.num_computed],
            blocks=sequence.blocks[:num_used],
            paused_at=time.monotonic(),
            tool_name=sequence.tool_name,
        )
        sequence.blocks = []
        self._sessions[session.session_id] = session
        self._approach.on_pause(session)

    def take(self, session_id: str) -> KVSnapshot:
        """Remove a session whose blocks are all in the pool and return a copy of them."""
        session = self._sessions[session_id]
        snapshot = self._cache.copy_out(session.blocks, 0, len(session.tokens))
        self.forget(session_id)
        return snapshot

    def add(self, session_id: str, tokens: list[int], snapshot: KVSnapshot) -> None:
        """Add a session that starts outside the pool."""
        self._sessions[session_id] = PausedSession(
            session_id, tokens, [], time.monotonic(), stash=InMemoryStash(snapshot)
        )

    def note_return(self, session_id: str) -> None:
        """Called when the agent's next request arrives. Its tool is done now."""
        session = self._sessions.get(session_id)
        if session and not session.is_back:
            session.is_back = True
            self._costs.record_tool(session.tool_name, time.monotonic() - session.paused_at)

    def resume(self, sequence: Sequence, first_chunk: int) -> ResumeResult:
        """Give the agent's keys and values to its next request.

        The sequence may already own blocks from the prefix cache. It gets better ones only
        if the paused session covers more tokens. It also gets room for `first_chunk` new
        tokens. This way it can start running right away. If the result is not READY
        then nothing has changed and we can try again later.
        """
        session = self._sessions.get(sequence.session_id)
        if session is None:
            return ResumeResult.READY
        usable = self._count_usable_tokens(session, sequence)
        if usable <= sequence.num_computed:
            self.forget(session.session_id)
            return ResumeResult.READY

        if session.stash:
            session.stash.start_loading()
            if not session.stash.is_ready():
                return ResumeResult.STILL_LOADING
            if session.stash.load() is None:
                # The data is gone. The model reads the history again.
                self.forget(session.session_id)
                return ResumeResult.READY

        num_tokens = min(usable + first_chunk, len(sequence.tokens))
        if not self._restore(session, sequence, usable, num_tokens):
            return ResumeResult.NO_ROOM
        self.forget(session.session_id)
        return ResumeResult.READY

    def make_room(self, num_blocks: int, keep: PausedSession | None = None) -> None:
        """Ask the approach to free memory. Leaves the session alone that is coming back."""
        others = [session for session in self._sessions.values() if session is not keep]
        self._approach.make_room(others, num_blocks)

    def drop_oldest(self) -> bool:
        """Last way out when nothing can run. Returns False if there is nobody to drop."""
        if not self._sessions:
            return False
        oldest = min(self._sessions.values(), key=lambda s: s.paused_at)
        self.forget(oldest.session_id)
        return True

    def forget(self, session_id: str) -> None:
        session = self._sessions.pop(session_id, None)
        if session:
            self._allocator.release(session.blocks)
            if session.stash:
                session.stash.discard()

    def _count_usable_tokens(self, session: PausedSession, sequence: Sequence) -> int:
        """How many tokens from the start are the same in both.

        A client can edit its history. Then only the part before the edit is still valid.
        """
        limit = min(len(session.tokens), len(sequence.tokens) - 1)
        if session.tokens[:limit] == sequence.tokens[:limit]:
            same = limit
        else:
            same = next(i for i in range(limit) if session.tokens[i] != sequence.tokens[i])
        if same < len(session.tokens):
            # The next token would go into the middle of a full block. Others may share that
            # block. So we go back to where it starts.
            same -= same % self._cache.block_size
        return same

    def _restore(
        self, session: PausedSession, sequence: Sequence, usable: int, num_tokens: int
    ) -> bool:
        """Build the sequence's block list. Fills in the stashed part if there is one."""
        blocks, num_ready = self._blocks_in_pool(session, sequence, usable)
        num_missing = blocks_needed(num_tokens, self._cache.block_size) - len(blocks)
        new_blocks = self._allocate(num_missing, blocks[-1] if blocks else None, session)
        if new_blocks is None:
            return False

        self._allocator.share(blocks)
        self._allocator.release(sequence.blocks)
        sequence.blocks = blocks + new_blocks
        if num_ready < usable:
            first = session.first_stashed_token
            missing = session.stash.load().between(num_ready - first, usable - first)
            self._cache.copy_in(missing, sequence.blocks, start=num_ready)
        sequence.num_computed = usable
        return True

    def _blocks_in_pool(self, session, sequence, usable: int) -> tuple[list[int], int]:
        """Return blocks we can use as they are and how many tokens they cover."""
        if session.stash is None:
            return session.blocks[: blocks_needed(usable, self._cache.block_size)], usable
        if sequence.num_computed >= session.first_stashed_token:
            return sequence.blocks, sequence.num_computed
        return session.blocks, session.first_stashed_token

    def _allocate(self, count: int, after: int | None, session: PausedSession):
        blocks = self._allocator.allocate(max(0, count), after)
        if blocks is None:
            self.make_room(count, keep=session)
            blocks = self._allocator.allocate(count, after)
        return blocks
