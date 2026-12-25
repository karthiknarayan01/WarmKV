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

    @property
    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def add(self, sequence: Sequence) -> None:
        if sequence.prompt_length > self._config.max_batch_tokens:
            raise ValueError(f"The prompt is longer than {self._config.max_batch_tokens} tokens")
        if self._blocks_for_whole_life(sequence) > self._allocator.num_blocks:
            raise ValueError("The request needs more KV blocks than the engine has")
        self.waiting.append(sequence)

    def schedule(self) -> list[ScheduledChunk]:
        """Build the next batch. Running requests go first and new ones fill the rest."""
        budget = self._config.max_batch_tokens
        batch = [_all_remaining(sequence) for sequence in self.running]
        budget -= sum(chunk.count for chunk in batch)

        while self.waiting and len(self.running) < self._config.max_running:
            sequence = self.waiting[0]
            if sequence.num_uncomputed > budget or not self._reserve_blocks(sequence):
                break
            self.running.append(self.waiting.popleft())
            batch.append(_all_remaining(sequence))
            budget -= batch[-1].count
        return batch

    def finish(self, sequence: Sequence) -> None:
        self.running.remove(sequence)
        self._allocator.release(sequence.blocks)
        sequence.blocks = []

    def _reserve_blocks(self, sequence: Sequence) -> bool:
        blocks = self._allocator.allocate(self._blocks_for_whole_life(sequence))
        if blocks is None:
            return False
        sequence.blocks = blocks
        return True

    def _blocks_for_whole_life(self, sequence: Sequence) -> int:
        longest = sequence.prompt_length + sequence.params.max_tokens
        return blocks_needed(longest, self._config.block_size)


def _all_remaining(sequence: Sequence) -> ScheduledChunk:
    return ScheduledChunk(sequence, sequence.num_computed, sequence.num_uncomputed)
