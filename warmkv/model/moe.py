"""A mixture of experts (MoE) layer. It replaces the MLP in models like Mixtral.

There are several small MLPs called experts. A tiny network called the gate scores them for
each token. Only the best few run. So the model can hold a lot of knowledge while each token
pays for a small part of it.
"""

import mlx.core as mx
import mlx.nn as nn

from warmkv.model.config import ModelConfig


class MixtureOfExperts(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.num_chosen = config.num_experts_per_token
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.experts = Experts(config.num_experts, config.hidden_size, config.intermediate_size)

    def __call__(self, x: mx.array) -> mx.array:
        chosen, shares = self.choose_experts(x)
        answers = self.experts(x[:, None], chosen)
        return (answers * shares[..., None]).sum(axis=1)

    def choose_experts(self, x: mx.array) -> tuple[mx.array, mx.array]:
        """Return the best experts for each token and how much each one counts."""
        scores = mx.softmax(self.gate(x).astype(mx.float32), axis=-1)
        chosen = mx.argpartition(-scores, self.num_chosen - 1, axis=-1)[:, : self.num_chosen]
        shares = mx.take_along_axis(scores, chosen, axis=-1)
        shares = shares / shares.sum(axis=-1, keepdims=True)
        return chosen, shares.astype(x.dtype)


class Experts(nn.Module):
    """All experts stacked into one array per weight. The first axis is the expert number."""

    def __init__(self, num_experts: int, hidden_size: int, intermediate_size: int):
        super().__init__()
        scale = hidden_size**-0.5
        up_shape = (num_experts, intermediate_size, hidden_size)
        self.gate_proj = mx.random.normal(up_shape, scale=scale)
        self.up_proj = mx.random.normal(up_shape, scale=scale)
        self.down_proj = mx.random.normal(
            (num_experts, hidden_size, intermediate_size), scale=scale
        )

    def __call__(self, x: mx.array, chosen: mx.array) -> mx.array:
        """Run token `x[i, j]` through expert `chosen[i, j]`. `x` can be the same for all j."""
        x = x[..., None, :]
        hidden = nn.silu(_multiply(x, self.gate_proj, chosen)) * _multiply(x, self.up_proj, chosen)
        return _multiply(hidden, self.down_proj, chosen)[..., 0, :]


def _multiply(x: mx.array, weights: mx.array, chosen: mx.array) -> mx.array:
    """Multiply each row by the weights of its own expert in a single call."""
    return mx.gather_mm(x, weights.swapaxes(1, 2), rhs_indices=chosen)
