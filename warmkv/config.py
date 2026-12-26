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
    prefix_caching: let requests that start with the same tokens share their KV blocks.
    overlap_steps: prepare the next step while the GPU is still busy with the current one.
    max_guesses: how many tokens to guess ahead per reply. 0 turns guessing off. Guessing
        needs the real tokens of the last step. So it also turns `overlap_steps` off.
    guess_in_free_rows: only guess as much as fits in rows that the GPU computes anyway. The
        replies share these rows. `max_guesses` is then the most that one reply can get.
    pause_approach: what to do with the KV cache of an agent that waits for a tool.
    compress_bits: how many bits the "compress" approach keeps per number. 4 or 8.
    ssd_folder: where the "ssd" approach saves files. The system's temp folder if not set.
    ssd_limit_gb: the most disk space the "ssd" approach may use.
    adaptive_may_compress: let the "adaptive" approach compress. Turn this off if replies
        must be exactly the same as without a pause.
    """

    num_blocks: int = 1024
    block_size: int = 16
    max_batch_tokens: int = 512
    max_running: int = 32
    prefix_caching: bool = True
    overlap_steps: bool = True
    max_guesses: int = 0
    guess_in_free_rows: bool = False
    pause_approach: str = "adaptive"
    compress_bits: int = 4
    ssd_folder: str | None = None
    ssd_limit_gb: float = 4.0
    adaptive_may_compress: bool = True

    def __post_init__(self):
        if self.max_guesses:
            self.overlap_steps = False
