"""A copy of some of a sequence's keys and values that lives outside the KV pool."""

from dataclasses import dataclass

import mlx.core as mx


@dataclass(frozen=True)
class KVSnapshot:
    """One array per layer. Each has the shape (kv_heads, tokens, head_dim)."""

    keys: list[mx.array]
    values: list[mx.array]

    @property
    def num_tokens(self) -> int:
        return self.keys[0].shape[1]

    @property
    def num_bytes(self) -> int:
        return sum(array.nbytes for array in [*self.keys, *self.values])

    def between(self, start: int, end: int) -> "KVSnapshot":
        """Keep only tokens `start` to `end`. Positions count from the snapshot's start."""
        return KVSnapshot(
            [array[:, start:end] for array in self.keys],
            [array[:, start:end] for array in self.values],
        )
