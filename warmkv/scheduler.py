"""Decides which requests take part in each step."""

from collections import deque
from dataclasses import dataclass, field, replace

from warmkv.config import EngineConfig
from warmkv.guess_budget import share_guesses
from warmkv.kv.allocator import BlockAllocator, blocks_needed
from warmkv.kv.block_mover import BlockMover
from warmkv.pause.paused_sessions import PausedSessions, ResumeResult
from warmkv.sequence import Sequence
from warmkv.speculation import guess_from_history

# Many requests allow far longer replies than they need. So we don't keep room for all of it.
MOST_ROOM = 64


@dataclass(frozen=True)
class ScheduledChunk:
    """Tokens of one sequence to process in this step."""

    sequence: Sequence
    start: int
    count: int
    # Guessed tokens that come after the known ones.
    guesses: list[int] = field(default_factory=list)

    @property
    def can_guess(self) -> bool:
        """True if the model reads just the newest token. We only guess for finished prompts."""
        return self.count == self.sequence.num_uncomputed == 1

    @property
    def reaches_the_end(self) -> bool:
        """True if this chunk includes the last known token. Only then can we pick the next."""
        return self.start + self.count == len(self.sequence.tokens)


class Scheduler:
    def __init__(
        self,
        config: EngineConfig,
        allocator: BlockAllocator,
        sessions: PausedSessions,
        mover: BlockMover,
        step_times: list[float] | None = None,
    ):
        """`step_times[n]` is the time for a step with n rows. See `guess_budget`."""
        self._config = config
        self._step_times = step_times
        self._allocator = allocator
        self._sessions = sessions
        self._mover = mover
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.num_preemptions = 0
        self.num_reused_tokens = 0
        # These only matter while a batch is being built.
        self._budget = 0
        self._just_preempted = False
        # True if a request waits for its keys and values to arrive from disk.
        self.is_loading = False

    @property
    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def add(self, sequence: Sequence) -> None:
        if self._blocks_for_whole_life(sequence) > self._allocator.num_blocks:
            raise ValueError("The request needs more KV blocks than the engine has")
        self.waiting.append(sequence)

    def schedule(self) -> list[ScheduledChunk]:
        """Build the next batch. Running requests go first and new ones fill the rest."""
        self._budget = self._config.max_batch_tokens
        self._just_preempted = False
        batch = self._continue_running()
        if not self._just_preempted:
            # After a preemption memory is tight. A new request would push someone else out.
            batch += self._admit_waiting()
            while self._is_stuck(batch) and self._sessions.drop_oldest():
                batch = self._admit_waiting()
        return self._add_guesses(batch)

    def find(self, request_id: str) -> Sequence | None:
        everyone = [*self.running, *self.waiting]
        return next((s for s in everyone if s.request_id == request_id), None)

    def finish(self, sequence: Sequence) -> None:
        # It can be in the waiting queue if it was preempted while its last token was pending.
        queue = self.running if sequence in self.running else self.waiting
        queue.remove(sequence)
        self._release_blocks(sequence)

    def _continue_running(self) -> list[ScheduledChunk]:
        """Give every running request its next step. Oldest requests get memory first."""
        batch = []
        # Requests that are writing a reply need only one token each. Serve them before the
        # ones still reading a long prompt so that nobody's reply stalls.
        for sequence in sorted(self.running, key=lambda s: s.num_uncomputed > 1):
            if self._budget == 0:
                break
            if sequence.has_all_tokens:
                continue  # Its last token is still on the GPU. There is nothing left to run.
            count = self._affordable(sequence)
            while sequence in self.running and not self._grow_blocks(sequence, count):
                self._preempt(self.running[-1])
            if sequence in self.running:
                batch.append(self._next_chunk(sequence))
        # Someone can be preempted after we already gave them a chunk.
        return [chunk for chunk in batch if chunk.sequence in self.running]

    def _admit_waiting(self) -> list[ScheduledChunk]:
        batch = []
        self.is_loading = False
        for sequence in list(self.waiting):
            if not self._budget or len(self.running) >= self._config.max_running:
                break
            result = self._prepare_to_start(sequence)
            if result is not ResumeResult.READY:
                self._release_blocks(sequence)
            if result is ResumeResult.STILL_LOADING:
                # Its keys and values are on their way. Others don't have to wait for that.
                self.is_loading = True
                continue
            if result is ResumeResult.NO_ROOM:
                break
            self.num_reused_tokens += sequence.num_computed
            self.waiting.remove(sequence)
            self.running.append(sequence)
            batch.append(self._next_chunk(sequence))
        return batch

    def _prepare_to_start(self, sequence: Sequence) -> ResumeResult:
        """Reuse everything we already have for this request and get room for its first chunk."""
        self._reuse_prefix(sequence)
        if sequence.session_id:
            result = self._sessions.resume(sequence, first_chunk=self._affordable(sequence))
            if result is not ResumeResult.READY:
                return result
        has_room = self._grow_blocks(sequence, self._affordable(sequence))
        return ResumeResult.READY if has_room else ResumeResult.NO_ROOM

    def _is_stuck(self, batch: list[ScheduledChunk]) -> bool:
        """True if paused agents hold so much memory that nobody can run."""
        return bool(self.waiting) and not (batch or self.running or self.is_loading)

    def _reuse_prefix(self, sequence: Sequence) -> None:
        """Skip the tokens whose keys and values are already in the cache."""
        if not self._config.prefix_caching:
            return
        sequence.hash_full_blocks(self._config.block_size)
        # Leave at least one token out. The model must run on something to pick the next one.
        most_blocks = (len(sequence.tokens) - 1) // self._config.block_size
        sequence.blocks = self._allocator.find_prefix(sequence.block_hashes[:most_blocks])
        sequence.num_computed = len(sequence.blocks) * self._config.block_size

    def _next_chunk(self, sequence: Sequence) -> ScheduledChunk:
        """Take as many of the sequence's unread tokens as the budget allows."""
        count = self._affordable(sequence)
        self._budget -= count
        return ScheduledChunk(sequence, sequence.num_computed, count)

    def _add_guesses(self, batch: list[ScheduledChunk]) -> list[ScheduledChunk]:
        """Fill what is left of the step with guesses. Never push anyone out for it."""
        for chunk in batch:
            chunk.sequence.guesses = self._guess(chunk)
        shares = self._share_guesses(batch)
        return [
            replace(chunk, guesses=chunk.sequence.guesses[:share])
            if self._grow_blocks(chunk.sequence, chunk.count + share)
            else chunk
            for chunk, share in zip(batch, shares, strict=True)
        ]

    def _share_guesses(self, batch: list[ScheduledChunk]) -> list[int]:
        """Decide how many guesses each chunk may add."""
        wanted = [len(chunk.sequence.guesses) for chunk in batch]
        if self._step_times is None:
            shares = []
            for count in wanted:
                shares.append(min(count, self._budget))
                self._budget -= shares[-1]
            return shares
        num_rows = sum(chunk.count for chunk in batch)
        return share_guesses(
            num_rows,
            num_replies=sum(chunk.reaches_the_end for chunk in batch),
            step_times=self._step_times[: num_rows + self._budget + 1],
            hit_rates=[chunk.sequence.guess_hit_rate for chunk in batch],
            wanted=wanted,
        )

    def _guess(self, chunk: ScheduledChunk) -> list[int]:
        if not chunk.can_guess:
            return []
        sequence = chunk.sequence
        # The model always adds one token of its own after the accepted guesses.
        still_wanted = sequence.params.max_tokens - sequence.num_generated - 1
        return guess_from_history(
            sequence.tokens, max_guesses=min(self._config.max_guesses, still_wanted)
        )

    def _affordable(self, sequence: Sequence) -> int:
        """How many of the sequence's unread tokens fit in this step."""
        return min(sequence.num_uncomputed, self._budget)

    def _grow_blocks(self, sequence: Sequence, count: int) -> bool:
        """Make sure the next `count` tokens have room. Returns False if memory is full."""
        needed = blocks_needed(sequence.num_computed + count, self._config.block_size)
        last_block = sequence.blocks[-1] if sequence.blocks else None
        num_missing = max(0, needed - len(sequence.blocks))
        room = min(MOST_ROOM, max(0, self._blocks_for_whole_life(sequence) - needed))
        new_blocks = self._allocator.allocate(num_missing, last_block, room)
        if new_blocks is None:
            # Take memory from agents that wait before taking it from anyone who runs.
            self._sessions.make_room(num_missing)
            new_blocks = self._allocator.allocate(num_missing, last_block, room)
        if new_blocks is None:
            return False
        sequence.blocks += new_blocks
        if new_blocks:
            self._mover.tidy(sequence, room)
        return True

    def _preempt(self, sequence: Sequence) -> None:
        """Take all memory from a request and put it back at the front of the queue.

        It keeps the tokens it already generated. The model reads them again later as if
        they were part of the prompt.
        """
        self.running.remove(sequence)
        self._release_blocks(sequence)
        self.waiting.appendleft(sequence)
        self._just_preempted = True
        self.num_preemptions += 1

    def _release_blocks(self, sequence: Sequence) -> None:
        self._allocator.release(sequence.blocks)
        sequence.blocks = []
        sequence.num_computed = 0

    def _blocks_for_whole_life(self, sequence: Sequence) -> int:
        longest = sequence.prompt_length + sequence.params.max_tokens
        return blocks_needed(longest, self._config.block_size)
