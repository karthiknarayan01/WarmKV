"""Settings for the engine."""

from dataclasses import dataclass


@dataclass
class EngineConfig:
    """
    num_blocks: how many KV blocks to reserve. This decides how much memory the cache uses.
    block_size: tokens per block.
    max_batch_tokens: the most tokens the model processes in one step. Longer prompts are
        split over several steps. Lower means steadier replies. Higher means faster prompts.
    max_running: the most requests that can generate at the same time.
    """

    num_blocks: int = 1024
    block_size: int = 16
    max_batch_tokens: int = 512
    max_running: int = 32
