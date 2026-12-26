"""Decides which requests take part in each step."""

from collections import deque
from dataclasses import dataclass

from warmkv.config import EngineConfig
from warmkv.kv.allocator import BlockAllocator, blocks_needed
from warmkv.sequence import Sequence


@dataclass(frozen=True)
class ScheduledChunk:
    """Tokens of one sequence to process in this step."""

    sequence: Sequence
    start: int
    count: int

    @property
    def reaches_the_end(self) -> bool:
        """True if this chunk includes the last known token. Only then can we pick the next."""
        return self.start + self.count == len(self.sequence.tokens)


class Scheduler:
    def __init__(self, config: EngineConfig, allocator: BlockAllocator):
        self._config = config
        self._allocator = allocator
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.num_preemptions = 0
        self.num_reused_tokens = 0
        # These two only matter while a batch is being built.
        self._budget = 0
        self._just_preempted = False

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
        return batch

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
            while sequence in self.running and not self._grow_blocks(sequence):
                self._preempt(self.running[-1])
            if sequence in self.running:
                batch.append(self._next_chunk(sequence))
        # Someone can be preempted after we already gave them a chunk.
        return [chunk for chunk in batch if chunk.sequence in self.running]

    def _admit_waiting(self) -> list[ScheduledChunk]:
        batch = []
        while self.waiting and self._budget and len(self.running) < self._config.max_running:
            sequence = self.waiting[0]
            self._reuse_prefix(sequence)
            if not self._grow_blocks(sequence):
                self._release_blocks(sequence)
                break
            self.num_reused_tokens += sequence.num_computed
            self.running.append(self.waiting.popleft())
            batch.append(self._next_chunk(sequence))
        return batch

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
        count = min(sequence.num_uncomputed, self._budget)
        self._budget -= count
        return ScheduledChunk(sequence, sequence.num_computed, count)

    def _grow_blocks(self, sequence: Sequence) -> bool:
        """Make sure the next chunk has room. Returns False if memory is full."""
        end = sequence.num_computed + min(sequence.num_uncomputed, self._budget)
        needed = blocks_needed(end, self._config.block_size)
        last_block = sequence.blocks[-1] if sequence.blocks else None
        new_blocks = self._allocator.allocate(max(0, needed - len(sequence.blocks)), last_block)
        if new_blocks is None:
            return False
        sequence.blocks += new_blocks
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
