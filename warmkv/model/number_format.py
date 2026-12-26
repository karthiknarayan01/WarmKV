"""Pick the 16-bit number format that this chip is fast at.

There are two of them. float16 is more precise. bfloat16 can hold much larger numbers. Most
Llama checkpoints are saved in bfloat16.

The GPUs in M1 and M2 chips have no hardware for bfloat16. They can still run it but every
calculation takes a detour through 32-bit numbers. So we convert the weights once while
loading and use float16 from then on. The GPUs in M3 and newer chips handle both formats.
"""

import re

import mlx.core as mx

# Apple numbers its GPU designs. M1 is 13, M2 is 14 and M3 is 15.
FIRST_DESIGN_WITH_BFLOAT16 = 15

FORMATS = {"float16": mx.float16, "bfloat16": mx.bfloat16, "float32": mx.float32}


def choose_format(saved_format: mx.Dtype, gpu_name: str | None = None) -> mx.Dtype:
    """Return the format to run a checkpoint in. `saved_format` is how it was saved.

    `gpu_name` looks like "applegpu_g13s". We ask MLX for it if it is not given.
    """
    if saved_format == mx.bfloat16 and _has_bfloat16(gpu_name or _current_gpu_name()):
        return mx.bfloat16
    return mx.float16


def _has_bfloat16(gpu_name: str) -> bool:
    match = re.fullmatch(r"applegpu_g(\d+)\w*", gpu_name)
    return bool(match) and int(match.group(1)) >= FIRST_DESIGN_WITH_BFLOAT16


def _current_gpu_name() -> str:
    return str(mx.device_info().get("architecture", ""))
