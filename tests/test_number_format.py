import mlx.core as mx
import pytest
from checkpoints import save_checkpoint
from conftest import tiny_config
from helpers import expected_outputs, random_prompts

from warmkv.engine import Engine
from warmkv.model import Llama
from warmkv.model.loader import load_model
from warmkv.model.number_format import choose_format
from warmkv.sampling import SamplingParams

M1_PRO, M2, M3_MAX, M5 = "applegpu_g13s", "applegpu_g14g", "applegpu_g15s", "applegpu_g17g"


@pytest.mark.parametrize(
    "gpu_name, expected",
    [(M1_PRO, mx.float16), (M2, mx.float16), (M3_MAX, mx.bfloat16), (M5, mx.bfloat16)],
)
def test_bfloat16_is_only_kept_on_chips_that_support_it(gpu_name, expected):
    assert choose_format(mx.bfloat16, gpu_name) == expected


@pytest.mark.parametrize("gpu_name", [M1_PRO, M3_MAX])
def test_float16_checkpoints_stay_as_they_are(gpu_name):
    assert choose_format(mx.float16, gpu_name) == mx.float16


def test_unknown_hardware_gets_float16():
    assert choose_format(mx.bfloat16, "x86_64") == mx.float16


@pytest.mark.parametrize("gpu_name, expected", [(M1_PRO, mx.float16), (M3_MAX, mx.bfloat16)])
def test_weights_and_kv_cache_use_the_chosen_format(tmp_path, monkeypatch, gpu_name, expected):
    monkeypatch.setattr("warmkv.model.number_format._current_gpu_name", lambda: gpu_name)
    model = Llama(tiny_config(vocab_size=256))
    model.set_dtype(mx.bfloat16)
    save_checkpoint(model, tmp_path)

    loaded = load_model(str(tmp_path))
    engine = Engine(loaded)
    assert loaded.embed_tokens.weight.dtype == expected
    assert engine._runner._cache.keys[0].dtype == expected

    prompts, params = random_prompts(3), SamplingParams(max_tokens=6)
    assert engine.generate(prompts, params) == expected_outputs(loaded, prompts, params)
