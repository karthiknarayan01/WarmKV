"""How much longer does a step take with one more row?

A step has one row for every token it reads. If the GPU works in groups of 8 rows then 5 rows
take as long as 8. The time stays flat inside a group and jumps when a new group starts.
"""

from warmkv.config import EngineConfig
from warmkv.kv.paged import PagedKVCache
from warmkv.model import Llama
from warmkv.model_runner import ModelRunner
from warmkv.step_times import CONTEXT_TOKENS, MOST_ROWS, measure_step_times


def measure_row_cost(model: Llama, rounds: int = 20) -> dict[str, float]:
    """Return the seconds one step takes for every number of rows from 1 to 32."""
    block_size = EngineConfig.block_size
    num_blocks = MOST_ROWS * (CONTEXT_TOKENS // block_size + 1)
    cache = PagedKVCache(model.config, num_blocks, block_size, model.norm.weight.dtype)
    times = measure_step_times(ModelRunner(model, cache), num_blocks, block_size, rounds)
    # Results are saved as JSON. That only allows text as keys.
    return {str(rows): times[rows] for rows in range(1, MOST_ROWS + 1)}
