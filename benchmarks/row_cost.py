"""How much longer does a step take with one more row?

A step has one row for every token it reads. If the GPU works in groups of 8 rows then 5 rows
take as long as 8. The time stays flat inside a group and jumps when a new group starts.
"""

import random
from statistics import median

from warmkv.config import EngineConfig
from warmkv.kv.allocator import blocks_needed
from warmkv.kv.paged import PagedKVCache
from warmkv.model import Llama
from warmkv.model_runner import ModelRunner
from warmkv.sampling import SamplingParams
from warmkv.scheduler import ScheduledChunk
from warmkv.sequence import Sequence

MOST_ROWS = 32


def measure_row_cost(model: Llama, rounds: int = 20, context: int = 512) -> dict[str, float]:
    """Return the seconds one step takes for every number of rows from 1 to 32.

    Each row is the next token of a different reply. Each reply already has `context` tokens
    in the cache.
    """
    replies, runner = _create_replies(model, context)
    seconds: dict[int, list[float]] = {rows: [] for rows in range(1, MOST_ROWS + 1)}
    # The first round is slow because the GPU programs still have to be loaded.
    for round_number in range(rounds + 1):
        # A laptop gets slower as it heats up. A new order each time spreads that evenly.
        for rows in random.sample(list(seconds), len(seconds)):
            took = _time_one_step(runner, replies[:rows])
            if round_number > 0:
                seconds[rows].append(took)
    # Results are saved as JSON. That only allows text as keys.
    return {str(rows): median(times) for rows, times in seconds.items()}


def _create_replies(model: Llama, context: int) -> tuple[list[ScheduledChunk], ModelRunner]:
    """Pretend that 32 replies are being written. The cache is empty but just as big.

    The GPU does the same work no matter which numbers are in the cache.
    """
    block_size = EngineConfig.block_size
    blocks_each = blocks_needed(context + 1, block_size)
    dtype = model.norm.weight.dtype
    cache = PagedKVCache(model.config, MOST_ROWS * blocks_each, block_size, dtype)
    replies = []
    for number in range(MOST_ROWS):
        sequence = Sequence(str(number), [1] * (context + 1), SamplingParams())
        sequence.blocks = list(range(number * blocks_each, (number + 1) * blocks_each))
        replies.append(ScheduledChunk(sequence, start=context, count=1))
    return replies, ModelRunner(model, cache)


def _time_one_step(runner: ModelRunner, batch: list[ScheduledChunk]) -> float:
    step = runner.build(batch, previous=None)
    step.start()
    return step.wait()
