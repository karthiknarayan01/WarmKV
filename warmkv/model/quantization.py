"""Store weights in fewer bits.

Every group of 64 weights shares two numbers called scale and bias. Each weight is stored
as a small whole number. With 4 bits that is 0 to 15. The model gets the value back with:

    weight = scale * small_number + bias

This happens inside the matrix multiply so the full weights never exist in memory. Reading
weights from memory is what limits token generation. A smaller model is a faster one.
"""

from collections.abc import Container

import mlx.nn as nn

GROUP_SIZE = 64


def quantize_weights(model: nn.Module, bits: int, group_size: int = GROUP_SIZE) -> None:
    """Shrink a loaded model in place."""
    if bits not in (4, 8):
        raise ValueError("Weights can be stored in 4 or 8 bits")
    nn.quantize(model, group_size=group_size, bits=bits)


def prepare_for_quantized_checkpoint(
    model: nn.Module, settings: dict, weight_names: Container[str]
) -> None:
    """Swap in quantized layers so a checkpoint that is already small can be loaded.

    Some checkpoints keep a few layers at full size. Only the small ones come with scales.
    """
    nn.quantize(
        model,
        group_size=settings["group_size"],
        bits=settings["bits"],
        class_predicate=lambda path, _: f"{path}.scales" in weight_names,
    )
