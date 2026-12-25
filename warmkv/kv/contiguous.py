"""The simplest KV cache: one growing array per layer for one sequence."""

import mlx.core as mx

from warmkv.model.attention import causal_attention


class ContiguousKVCache:
    """Remembers keys and values so each token is processed only once."""

    def __init__(self, num_layers: int):
        self._keys: list[mx.array | None] = [None] * num_layers
        self._values: list[mx.array | None] = [None] * num_layers

    def attend(self, layer: int, q: mx.array, k: mx.array, v: mx.array) -> mx.array:
        keys = self._append(self._keys, layer, k)
        values = self._append(self._values, layer, v)
        return causal_attention(q, keys, values)

    def _append(self, store: list, layer: int, new: mx.array) -> mx.array:
        new = new.transpose(1, 0, 2)
        old = store[layer]
        store[layer] = new if old is None else mx.concatenate([old, new], axis=1)
        return store[layer]
