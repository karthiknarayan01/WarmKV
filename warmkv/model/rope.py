"""Rotary position embeddings (RoPE).

RoPE tells the model where a token sits by rotating its query and key vectors.
Each pair of numbers in the vector rotates at its own speed. A later position
means a bigger rotation.
"""

import math

import mlx.core as mx

from warmkv.model.config import ModelConfig


class RotaryEmbedding:
    def __init__(self, config: ModelConfig):
        self.head_dim = config.head_dim
        self._periods = _rotation_periods(config)
        # Compute this now. The server runs the model from another thread and MLX does not
        # let one thread finish work that another one started.
        mx.eval(self._periods)

    def __call__(self, x: mx.array, positions: mx.array) -> mx.array:
        """Rotate `x` of shape (tokens, heads, head_dim) by each token's position."""
        # mx.fast.rope takes one offset per batch row. Treating every token as its own
        # row lets tokens from different requests sit side by side in one call.
        rotated = mx.fast.rope(
            x[:, :, None, :],
            self.head_dim,
            traditional=False,
            base=None,
            scale=1.0,
            offset=positions,
            freqs=self._periods,
        )
        return rotated[:, :, 0, :]


def _rotation_periods(config: ModelConfig) -> mx.array:
    """How many positions each pair needs for one radian of rotation."""
    exponents = mx.arange(0, config.head_dim, 2) / config.head_dim
    periods = config.rope_theta**exponents
    if config.rope_scaling:
        periods = _stretch_for_long_context(periods, config.rope_scaling)
    return periods


def _stretch_for_long_context(periods: mx.array, scaling: dict) -> mx.array:
    """Apply the Llama 3 rule that extends the context length.

    Slow pairs are slowed down further by `factor`. Fast pairs are left alone because
    they describe nearby words. Pairs in between are blended.
    """
    factor = scaling["factor"]
    low, high = scaling["low_freq_factor"], scaling["high_freq_factor"]
    original_length = scaling["original_max_position_embeddings"]

    wavelengths = 2 * math.pi * periods
    blend = mx.clip((original_length / wavelengths - low) / (high - low), 0.0, 1.0)
    return periods / ((1 - blend) / factor + blend)
