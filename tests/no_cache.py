"""The plainest way to run attention. Other tests compare their results with it."""

import mlx.core as mx

from warmkv.model.attention import causal_attention


class NoCache:
    """Attention over one full sequence with nothing remembered between calls."""

    def attend(self, layer: int, q: mx.array, k: mx.array, v: mx.array) -> mx.array:
        return causal_attention(q, k.transpose(1, 0, 2), v.transpose(1, 0, 2))
