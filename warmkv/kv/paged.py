"""A KV cache that stores every sequence in small blocks of one shared pool.

A block holds `block_size` tokens. A sequence keeps a list of its block numbers. Token
number 20 with 16 tokens per block lives in slot 4 of the sequence's second block.
The blocks of one sequence can be anywhere in the pool. Side by side is faster to read.
"""

from dataclasses import dataclass
from itertools import groupby

import mlx.core as mx
import numpy as np

from warmkv.kv.allocator import are_side_by_side, blocks_needed
from warmkv.kv.shared_attention import MOST_ROWS, SharedAttention, is_available
from warmkv.kv.snapshot import KVSnapshot
from warmkv.model.attention import causal_attention
from warmkv.model.config import ModelConfig


@dataclass(frozen=True)
class Span:
    """A run of tokens from one sequence that the model is about to process."""

    blocks: list[int]
    start: int
    count: int


class PagedKVCache:
    def __init__(self, config: ModelConfig, num_blocks: int, block_size: int, dtype: mx.Dtype):
        self.block_size = block_size
        # A slot is room for one token. Slots of one block sit next to each other.
        shape = (config.num_kv_heads, num_blocks * block_size, config.head_dim)
        self.keys = [mx.zeros(shape, dtype) for _ in range(config.num_layers)]
        self.values = [mx.zeros(shape, dtype) for _ in range(config.num_layers)]
        mx.eval(self.keys, self.values)

    @property
    def bytes_per_token(self) -> int:
        """Size of one token's keys and values in all layers."""
        num_heads, _, head_dim = self.keys[0].shape
        return 2 * len(self.keys) * num_heads * head_dim * self.keys[0].dtype.size

    def for_step(self, spans: list[Span]) -> "PagedAttention":
        """Prepare attention for one model pass over several sequences."""
        return PagedAttention(self, spans)

    def copy_out(self, blocks: list[int], start: int, end: int) -> KVSnapshot:
        """Copy tokens `start` to `end` of a sequence. The blocks can be reused right after."""
        # Reading by slot number always copies. A slice would only be a view. The next
        # write to the pool would then have to copy the whole pool to protect that view.
        slots = mx.array(self.slots(blocks, start, end))
        snapshot = KVSnapshot(
            [keys[:, slots] for keys in self.keys], [values[:, slots] for values in self.values]
        )
        mx.eval(snapshot.keys, snapshot.values)
        # The GPU must let go of the pool before anyone writes to it. See `ModelStep.start`.
        mx.synchronize()
        return snapshot

    def copy_in(self, snapshot: KVSnapshot, blocks: list[int], start: int) -> None:
        """Write a snapshot back so that its first token becomes token `start`."""
        slots = mx.array(self.slots(blocks, start, start + snapshot.num_tokens))
        for layer in range(len(self.keys)):
            self.keys[layer][:, slots] = snapshot.keys[layer]
            self.values[layer][:, slots] = snapshot.values[layer]

    def read_slots(self, blocks: list[int], num_tokens: int) -> slice | mx.array:
        """Describe how to read the first `num_tokens` tokens of a sequence.

        A slice reads straight from the pool. That works if the blocks sit side by side. An
        array of slot numbers works for any blocks but MLX has to copy the data together.
        """
        used = blocks[: blocks_needed(num_tokens, self.block_size)]
        if are_side_by_side(used):
            first_slot = used[0] * self.block_size
            return slice(first_slot, first_slot + num_tokens)
        return mx.array(self.slots(blocks, 0, num_tokens))

    def slots(self, blocks: list[int], start: int, end: int) -> np.ndarray:
        """Where tokens `start` to `end` of a sequence live in the pool."""
        tokens = np.arange(start, end)
        return np.array(blocks)[tokens // self.block_size] * self.block_size + (
            tokens % self.block_size
        )


class PagedAttention:
    """Attention for one model pass where each sequence only sees its own tokens."""

    def __init__(self, cache: PagedKVCache, spans: list[Span]):
        self._cache = cache
        # Work out all the locations once. Every layer uses the same ones.
        self._write_slots = mx.array(
            np.concatenate([cache.slots(s.blocks, s.start, s.start + s.count) for s in spans])
        )
        self._parts = _split_into_parts(cache, spans)

    def attend(self, layer: int, q: mx.array, k: mx.array, v: mx.array) -> mx.array:
        """Save the new keys and values. Then run attention for all sequences."""
        keys, values = self._cache.keys, self._cache.values
        keys[layer][:, self._write_slots] = k.transpose(1, 0, 2)
        values[layer][:, self._write_slots] = v.transpose(1, 0, 2)

        outputs, row = [], 0
        for part in self._parts:
            queries = q[row : row + part.num_rows]
            row += part.num_rows
            outputs.append(part(queries, keys[layer], values[layer]))
        return mx.concatenate(outputs) if len(outputs) > 1 else outputs[0]


class SingleAttention:
    """Runs one sequence with the attention that comes with MLX. Best for long prompts."""

    def __init__(self, cache: PagedKVCache, span: Span):
        self.num_rows = span.count
        self._slots = cache.read_slots(span.blocks, span.start + span.count)

    def __call__(self, q: mx.array, keys: mx.array, values: mx.array) -> mx.array:
        return causal_attention(q, keys[:, self._slots], values[:, self._slots])


def _split_into_parts(
    cache: PagedKVCache, spans: list[Span]
) -> list[SharedAttention | SingleAttention]:
    """Put sequences with few new tokens into one GPU job. The others run on their own."""
    if not is_available():
        return [SingleAttention(cache, span) for span in spans]
    parts = []
    for has_few_rows, group in groupby(spans, key=lambda span: span.count <= MOST_ROWS):
        if has_few_rows:
            parts.append(SharedAttention(list(group), cache.block_size))
        else:
            parts += [SingleAttention(cache, span) for span in group]
    return parts
