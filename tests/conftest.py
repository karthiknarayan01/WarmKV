"""A tiny random Llama. It is small enough to run on a CPU in milliseconds."""

import mlx.core as mx
import pytest

from warmkv.model import Llama, ModelConfig


def tiny_config(**changes) -> ModelConfig:
    settings = dict(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=128,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        head_dim=32,
        tie_word_embeddings=True,
    )
    return ModelConfig(**(settings | changes))


@pytest.fixture
def model() -> Llama:
    mx.random.seed(0)
    llama = Llama(tiny_config())
    mx.eval(llama.parameters())
    return llama
