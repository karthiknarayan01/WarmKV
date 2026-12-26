import mlx.core as mx
import numpy as np
import pytest
from conftest import tiny_config
from helpers import expected_outputs, random_prompts

from warmkv.engine import Engine
from warmkv.model import Llama
from warmkv.model.attention import NoCache
from warmkv.model.loader import load_model
from warmkv.sampling import SamplingParams


def test_scores_match_mixtral_from_hugging_face(tmp_path):
    torch = pytest.importorskip("torch")
    from transformers import MixtralConfig, MixtralForCausalLM

    torch.manual_seed(0)
    config = MixtralConfig(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_local_experts=4,
        num_experts_per_tok=2,
        sliding_window=None,
    )
    reference = MixtralForCausalLM(config).eval()
    reference.save_pretrained(tmp_path)
    ours = load_model(str(tmp_path), dtype=mx.float32)

    tokens = np.random.default_rng(0).integers(0, 97, size=30)
    with torch.no_grad():
        expected = reference(torch.tensor(tokens)[None]).logits[0].numpy()
    actual = ours.logits(ours(mx.array(tokens), mx.arange(30), NoCache()))
    np.testing.assert_allclose(np.array(actual), expected, atol=1e-4)


def test_engine_runs_a_moe_model():
    mx.random.seed(0)
    model = Llama(tiny_config(num_experts=4, num_experts_per_token=2))
    prompts, params = random_prompts(4), SamplingParams(max_tokens=8)
    assert Engine(model).generate(prompts, params) == expected_outputs(model, prompts, params)
