"""Attention for many sequences in one GPU job.

MLX can run attention for one sequence at a time. With 32 replies and 28 layers that is almost
900 small jobs per step and Python has to describe every one of them. Our own GPU program does
all replies of a layer in one job. It also finds the blocks by itself. So they can be anywhere.
"""

from pathlib import Path

import mlx.core as mx
import numpy as np

from warmkv.kv.allocator import blocks_needed

# The program goes through the tokens once per row. For more rows than this per sequence the
# attention that comes with MLX is faster.
MOST_ROWS = 8

# One threadgroup has 32 SIMD groups with 32 lanes.
THREADS_PER_GROUP = 1024

_program = mx.fast.metal_kernel(
    name="shared_attention",
    input_names=["queries", "keys", "values", "blocks", "first_block", "num_tokens"],
    output_names=["out"],
    source=(Path(__file__).parent / "shared_attention.metal").read_text(),
    compile_options={"math_mode": "fast"},
)


def is_available() -> bool:
    return mx.metal.is_available() and mx.default_device() == mx.gpu


class SharedAttention:
    """Knows for one step which blocks every row has to read. All layers use the same ones."""

    def __init__(self, spans: list, block_size: int):
        self._block_size = block_size
        self.num_rows = sum(span.count for span in spans)
        blocks, first_block, num_tokens = [], [], []
        for span in spans:
            for row in range(span.count):
                first_block.append(len(blocks))
                num_tokens.append(span.start + row + 1)
            blocks += span.blocks[: blocks_needed(span.start + span.count, block_size)]
        self._table = [_as_input(numbers) for numbers in (blocks, first_block, num_tokens)]

    def __call__(self, q: mx.array, keys: mx.array, values: mx.array) -> mx.array:
        num_rows, num_heads, head_dim = q.shape
        num_kv_heads, num_slots, _ = keys.shape
        return _program(
            inputs=[q, keys, values, *self._table],
            template=[
                ("T", q.dtype),
                ("NUM_HEADS", num_heads),
                ("HEADS_PER_KV", num_heads // num_kv_heads),
                ("HEAD_DIM", head_dim),
                ("BLOCK_SIZE", self._block_size),
                ("NUM_SLOTS", num_slots),
            ],
            grid=(THREADS_PER_GROUP * num_heads, num_rows, 1),
            threadgroup=(THREADS_PER_GROUP, 1, 1),
            output_shapes=[q.shape],
            output_dtypes=[q.dtype],
        )[0]


def _as_input(numbers: list[int]) -> mx.array:
    """MLX builds a different program for inputs with less than 8 numbers. So fill them up."""
    return mx.array(np.array(numbers + [0] * (8 - len(numbers)), dtype=np.uint32))
