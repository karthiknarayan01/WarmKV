"""Tensor parallelism: split every weight matrix so that each process holds a part.

A matrix multiply can be split in two ways.

    by output   Each process computes some of the output numbers. No talking needed.
    by input    Each process computes a partial sum of every output number. The partial
                sums have to be added up across all processes.

A split by output followed by a split by input fits together perfectly. The pieces that one
process makes in the first step are exactly the pieces it needs in the second. So attention
and the MLP each need just one round of communication.
"""

from dataclasses import replace

import mlx.core as mx
import mlx.nn as nn

from warmkv.model import Llama


def join_group(seed: int = 0) -> mx.distributed.Group:
    """Connect to the other processes that `mlx.launch` started.

    Every process runs the same engine on the same requests. They must also pick the same
    random tokens. So they all start from the same seed.
    """
    mx.random.seed(seed)
    return mx.distributed.init()


def split_model(model: Llama, group: mx.distributed.Group) -> None:
    """Keep only this process's part of the model. Call it before quantizing the weights."""
    rank, size = group.rank(), group.size()
    config = model.config
    if config.num_heads % size or config.num_kv_heads % size:
        raise ValueError(
            f"{config.num_heads} heads and {config.num_kv_heads} KV heads "
            f"cannot be split evenly over {size} processes"
        )

    for layer in model.layers:
        attention, mlp = layer.self_attn, layer.mlp
        for linear in (attention.q_proj, attention.k_proj, attention.v_proj):
            _split_by_output(linear, rank, size)
        _split_by_output(mlp.gate_proj, rank, size)
        _split_by_output(mlp.up_proj, rank, size)
        attention.o_proj = SplitByInput(attention.o_proj, group)
        mlp.down_proj = SplitByInput(mlp.down_proj, group)

    # Each process only caches keys and values for its own heads.
    model.config = replace(
        config, num_heads=config.num_heads // size, num_kv_heads=config.num_kv_heads // size
    )
    mx.eval(model.parameters())


class SplitByInput(nn.Module):
    """Computes a partial sum and adds up the results of all processes."""

    def __init__(self, linear: nn.Linear, group: mx.distributed.Group):
        super().__init__()
        linear.weight = _part(linear.weight, axis=1, rank=group.rank(), size=group.size())
        self.linear = linear
        self._group = group

    def __call__(self, x: mx.array) -> mx.array:
        return mx.distributed.all_sum(self.linear(x), group=self._group)


def _split_by_output(linear: nn.Linear, rank: int, size: int) -> None:
    linear.weight = _part(linear.weight, axis=0, rank=rank, size=size)


def _part(weight: mx.array, axis: int, rank: int, size: int) -> mx.array:
    if not mx.issubdtype(weight.dtype, mx.floating):
        raise ValueError("Split the model first and quantize it after that")
    # A split is only a view of the full matrix. Copy it so the rest can be freed.
    return mx.contiguous(mx.split(weight, size, axis=axis)[rank])
