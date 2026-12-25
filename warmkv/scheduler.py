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


class Scheduler:
    def __init__(self, config: EngineConfig, allocator: BlockAllocator):
        self._config = config
        self._allocator = allocator
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.num_preemptions = 0
        self._just_preempted = False

    @property
    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def add(self, sequence: Sequence) -> None:
        # A preempted request has to read its prompt and its reply again in one step.
        longest = sequence.prompt_length + sequence.params.max_tokens
        if longest > self._config.max_batch_tokens:
            raise ValueError(f"A request can use at most {self._config.max_batch_tokens} tokens")
        if self._blocks_for_whole_life(sequence) > self._allocator.num_blocks:
            raise ValueError("The request needs more KV blocks than the engine has")
        self.waiting.append(sequence)

    def schedule(self) -> list[ScheduledChunk]:
        """Build the next batch. Running requests go first and new ones fill the rest."""
        batch = self._continue_running()
        if self._just_preempted:
            # Memory is tight. A new request would only push someone else out.
            return batch

        budget = self._config.max_batch_tokens - sum(chunk.count for chunk in batch)
        while self.waiting and len(self.running) < self._config.max_running:
            sequence = self.waiting[0]
            if sequence.num_uncomputed > budget or not self._grow_blocks(sequence):
                break
            self.running.append(self.waiting.popleft())
            batch.append(_all_remaining(sequence))
            budget -= batch[-1].count
        return batch

    def finish(self, sequence: Sequence) -> None:
        self.running.remove(sequence)
        self._release_blocks(sequence)

    def _continue_running(self) -> list[ScheduledChunk]:
        """Give every running request its next step. Oldest requests get memory first."""
        self._just_preempted = False
        batch = []
        for sequence in list(self.running):
            while sequence in self.running and not self._grow_blocks(sequence):
                self._preempt(self.running[-1])
            if sequence in self.running:
                batch.append(_all_remaining(sequence))
        return batch

    def _grow_blocks(self, sequence: Sequence) -> bool:
        """Make sure there is a block for every token. Returns False if memory is full."""
        needed = blocks_needed(len(sequence.tokens), self._config.block_size)
        new_blocks = self._allocator.allocate(max(0, needed - len(sequence.blocks)))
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
        sequence.num_computed = 0
        self.waiting.appendleft(sequence)
        self._just_preempted = True
        self.num_preemptions += 1

    def _release_blocks(self, sequence: Sequence) -> None:
        self._allocator.release(sequence.blocks)
        sequence.blocks = []

    def _blocks_for_whole_life(self, sequence: Sequence) -> int:
        longest = sequence.prompt_length + sequence.params.max_tokens
        return blocks_needed(longest, self._config.block_size)


def _all_remaining(sequence: Sequence) -> ScheduledChunk:
    return ScheduledChunk(sequence, sequence.num_computed, sequence.num_uncomputed)
