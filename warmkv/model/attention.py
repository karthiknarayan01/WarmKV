"""The attention formula, shared by every kind of KV cache."""

import mlx.core as mx


def causal_attention(q: mx.array, k: mx.array, v: mx.array) -> mx.array:
    """Attention for one sequence, where a token only sees itself and earlier tokens.

    `q` is (new_tokens, heads, head_dim). `k` and `v` are (kv_heads, all_tokens, head_dim).
    The new tokens are the last ones in the sequence.
    """
    num_new = q.shape[0]
    out = mx.fast.scaled_dot_product_attention(
        q.transpose(1, 0, 2)[None],
        k[None],
        v[None],
        scale=q.shape[-1] ** -0.5,
        # A single new token is the last one. It can see everything so it needs no mask.
        mask="causal" if num_new > 1 else None,
    )
    return out[0].transpose(1, 0, 2)


class NoCache:
    """Attention over one full sequence with nothing remembered between calls."""

    def attend(self, layer: int, q: mx.array, k: mx.array, v: mx.array) -> mx.array:
        return causal_attention(q, k.transpose(1, 0, 2), v.transpose(1, 0, 2))
