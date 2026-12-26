"""Measure how long a step takes on this machine with 1, 2, 3 ... rows."""

import random
import time
from statistics import median

from warmkv.model_runner import ModelRunner
from warmkv.sampling import SamplingParams
from warmkv.scheduler import ScheduledChunk
from warmkv.sequence import Sequence

MOST_ROWS = 32
# Reading old keys and values takes time too. So every reply gets a cache of this size.
CONTEXT_TOKENS = 512


def measure_step_times(
    runner: ModelRunner, num_blocks: int, block_size: int, rounds: int = 3
) -> list[float]:
    """Return the seconds for each number of rows. Entry 0 is there so that entry n is n rows.

    Each row is the next token of a different reply. The KV pool must not be in use yet.
    """
    replies = _create_replies(num_blocks, block_size)
    seconds: dict[int, list[float]] = {rows: [] for rows in range(1, len(replies) + 1)}
    # The first round is slow because the GPU programs still have to be loaded.
    for round_number in range(rounds + 1):
        # A laptop gets slower as it heats up. A new order each time spreads that evenly.
        for rows in random.sample(list(seconds), len(seconds)):
            took = _time_one_step(runner, replies[:rows])
            if round_number > 0:
                seconds[rows].append(took)
    return [0.0] + [median(times) for times in seconds.values()]


def _create_replies(num_blocks: int, block_size: int) -> list[ScheduledChunk]:
    """Pretend that many replies are being written.

    Their caches are empty but just as big. The GPU does the same work no matter which numbers
    are in the cache. With a small pool there are fewer replies or smaller caches.
    """
    num_replies = min(MOST_ROWS, num_blocks)
    blocks_each = min(CONTEXT_TOKENS // block_size + 1, num_blocks // num_replies)
    start = (blocks_each - 1) * block_size
    replies = []
    for number in range(num_replies):
        sequence = Sequence(str(number), [1] * (start + 1), SamplingParams())
        sequence.blocks = list(range(number * blocks_each, (number + 1) * blocks_each))
        replies.append(ScheduledChunk(sequence, start=start, count=1))
    return replies


def _time_one_step(runner: ModelRunner, batch: list[ScheduledChunk]) -> float:
    """Include the time to prepare the step. The GPU has nothing to do until that is done."""
    started = time.perf_counter()
    step = runner.build(batch, previous=None)
    step.start()
    step.wait()
    return time.perf_counter() - started
