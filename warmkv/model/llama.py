"""The Llama transformer.

The model takes a flat list of tokens instead of a (batch, length) grid. Attention
is handed to an `Attend` object. That object decides which earlier tokens each token
can see. The model itself never needs to know how requests are batched or cached.
"""

from typing import Protocol

import mlx.core as mx
import mlx.nn as nn

from warmkv.model.config import ModelConfig
from warmkv.model.moe import MixtureOfExperts
from warmkv.model.rope import RotaryEmbedding


class Attend(Protocol):
    def attend(self, layer: int, q: mx.array, k: mx.array, v: mx.array) -> mx.array:
        """Run attention for one layer. All arrays are (tokens, heads, head_dim)."""


class Llama(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = [TransformerBlock(config, i) for i in range(config.num_layers)]
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)
        if not config.tie_word_embeddings:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def __call__(self, tokens: mx.array, positions: mx.array, attend: Attend) -> mx.array:
        """Return one hidden vector per token. Use `logits` to turn them into scores."""
        x = self.embed_tokens(tokens)
        for layer in self.layers:
            x = layer(x, positions, attend)
        return self.norm(x)

    def logits(self, hidden: mx.array) -> mx.array:
        """Score every word in the vocabulary. Call it only for tokens you will sample."""
        if self.config.tie_word_embeddings:
            return self.embed_tokens.as_linear(hidden)
        return self.lm_head(hidden)


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig, layer: int):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.self_attn = Attention(config, layer)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.mlp = MixtureOfExperts(config) if config.num_experts else MLP(config)

    def __call__(self, x: mx.array, positions: mx.array, attend: Attend) -> mx.array:
        x = x + self.self_attn(self.input_layernorm(x), positions, attend)
        return x + self.mlp(self.post_attention_layernorm(x))


class Attention(nn.Module):
    """Builds queries, keys and values. The `Attend` object does the rest."""

    def __init__(self, config: ModelConfig, layer: int):
        super().__init__()
        self.layer = layer
        self.head_dim = config.head_dim
        query_size = config.num_heads * config.head_dim
        kv_size = config.num_kv_heads * config.head_dim
        self.q_proj = nn.Linear(config.hidden_size, query_size, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, kv_size, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, kv_size, bias=False)
        self.o_proj = nn.Linear(query_size, config.hidden_size, bias=False)
        self._rope = RotaryEmbedding(config)

    def __call__(self, x: mx.array, positions: mx.array, attend: Attend) -> mx.array:
        num_tokens = x.shape[0]
        q = self.q_proj(x).reshape(num_tokens, -1, self.head_dim)
        k = self.k_proj(x).reshape(num_tokens, -1, self.head_dim)
        v = self.v_proj(x).reshape(num_tokens, -1, self.head_dim)

        out = attend.attend(self.layer, self._rope(q, positions), self._rope(k, positions), v)
        return self.o_proj(out.reshape(num_tokens, -1))


class MLP(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))
