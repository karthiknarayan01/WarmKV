"""Expert parallelism: spread the experts of a MoE model over several processes.

Each process holds some of the experts and looks after some of the tokens. A token often
needs an expert that lives somewhere else. So each layer sends tokens to the right process
and gets the answers back.
"""

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from warmkv.model import Llama
from warmkv.model.moe import MixtureOfExperts


def split_experts(model: Llama, group: mx.distributed.Group) -> None:
    """Keep only this process's experts. Everything else stays in every process.

    Run the engine with `overlap_steps=False`. Each layer has to look at the chosen experts
    before it can continue. So a step cannot be described ahead of time.
    """
    if model.config.num_experts % group.size():
        raise ValueError(
            f"{model.config.num_experts} experts cannot be split evenly "
            f"over {group.size()} processes"
        )
    for layer in model.layers:
        layer.mlp = SplitExperts(layer.mlp, group)
    mx.eval(model.parameters())


class SplitExperts(nn.Module):
    def __init__(self, full: MixtureOfExperts, group: mx.distributed.Group):
        super().__init__()
        self._group = group
        self._per_process = full.gate.weight.shape[0] // group.size()
        first = group.rank() * self._per_process
        for name, weights in full.experts.items():
            # Copy the part we keep so that the rest can be freed.
            full.experts[name] = mx.contiguous(weights[first : first + self._per_process])
        self.full = full

    def __call__(self, x: mx.array) -> mx.array:
        """Every process gets the same tokens, works on its share and returns all results."""
        num_tokens, size = x.shape[0], self._group.size()
        share = -(-num_tokens // size)
        padded = mx.pad(x, [(0, share * size - num_tokens), (0, 0)])
        mine = padded[self._group.rank() * share :][:share]

        chosen, weights = self.full.choose_experts(mine)
        answers = self._ask_experts(mine, np.array(chosen))
        mixed = (answers * weights[..., None]).sum(axis=1)
        return mx.distributed.all_gather(mixed, group=self._group)[:num_tokens]

    def _ask_experts(self, x: mx.array, chosen: np.ndarray) -> mx.array:
        """Send tokens to the processes that hold their experts and collect the answers."""
        rows, _ = np.indices(chosen.shape)
        rows, experts = rows.ravel(), chosen.ravel()
        owners = experts // self._per_process

        # Arrays must have the same shape everywhere. So all packages are as long as the
        # longest one. The unused places at the end are ignored later.
        outgoing = [np.flatnonzero(owners == rank) for rank in range(self._group.size())]
        longest = self._longest(outgoing)
        slots = np.stack([_fill_up(package, longest) for package in outgoing])

        tokens = self._exchange(x[mx.array(rows[slots])])
        local_experts = self._exchange(mx.array(experts[slots] % self._per_process))
        answers = self._exchange(self.full.experts(tokens, local_experts))

        # Put each answer back where its question came from.
        result = mx.zeros((len(experts), x.shape[1]), x.dtype)
        for rank, package in enumerate(outgoing):
            if len(package):
                result[mx.array(package)] = answers[rank, : len(package)]
        return result.reshape(*chosen.shape, -1)

    def _longest(self, packages: list[np.ndarray]) -> int:
        mine = mx.array(max(len(package) for package in packages))
        return mx.distributed.all_max(mine, group=self._group).item()

    def _exchange(self, packages: mx.array) -> mx.array:
        """Send `packages[i]` to process i. Returns one package from every process.

        This is called all-to-all. MLX does not have it. So everyone gets everything and
        keeps only what was meant for them.
        """
        everything = mx.distributed.all_gather(packages[None], group=self._group)
        return everything[:, self._group.rank()]


def _fill_up(package: np.ndarray, length: int) -> np.ndarray:
    return np.pad(package, (0, length - len(package)))
