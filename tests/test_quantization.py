import mlx.core as mx
import pytest
from checkpoints import save_checkpoint
from conftest import tiny_config
from helpers import expected_outputs, random_prompts
from mlx.utils import tree_flatten

from warmkv.engine import Engine
from warmkv.model import Llama
from warmkv.model.attention import NoCache
from warmkv.model.loader import load_model
from warmkv.model.quantization import quantize_weights
from warmkv.sampling import SamplingParams


def _size(model) -> int:
    return sum(value.nbytes for _, value in tree_flatten(model.parameters()))


def _scores(model) -> mx.array:
    tokens = mx.array(random_prompts(1)[0])
    return model.logits(model(tokens, mx.arange(len(tokens)), NoCache()))


@pytest.mark.parametrize("bits, expected_size, allowed_error", [(8, 0.29, 0.02), (4, 0.16, 0.3)])
def test_smaller_weights_give_almost_the_same_scores(model, bits, expected_size, allowed_error):
    original, original_size = _scores(model), _size(model)
    quantize_weights(model, bits)

    assert _size(model) / original_size == pytest.approx(expected_size, abs=0.02)
    error = mx.linalg.norm(_scores(model) - original) / mx.linalg.norm(original)
    assert error.item() < allowed_error


def test_engine_runs_a_quantized_model(model):
    quantize_weights(model, 4)
    prompts, params = random_prompts(4), SamplingParams(max_tokens=8)
    assert Engine(model).generate(prompts, params) == expected_outputs(model, prompts, params)


def test_loads_a_checkpoint_that_is_already_quantized(tmp_path):
    model = Llama(tiny_config(vocab_size=256))
    quantize_weights(model, 4)
    save_checkpoint(model, tmp_path, quantization={"bits": 4, "group_size": 64})
    loaded = load_model(str(tmp_path), dtype=mx.float32)
    assert mx.allclose(_scores(loaded), _scores(model), atol=1e-4).item()
