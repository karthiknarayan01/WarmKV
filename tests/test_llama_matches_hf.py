"""Compare our Llama with the Hugging Face one on the same random weights."""

import mlx.core as mx
import numpy as np
import pytest

from warmkv.model import Llama, ModelConfig
from warmkv.model.attention import NoCache

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

LLAMA3_SCALING = {
    "rope_type": "llama3",
    "factor": 8.0,
    "low_freq_factor": 1.0,
    "high_freq_factor": 4.0,
    "original_max_position_embeddings": 32,
}


@pytest.mark.parametrize("rope_scaling", [None, LLAMA3_SCALING])
@pytest.mark.parametrize("tied", [True, False])
def test_logits_match(rope_scaling, tied):
    rope = {"rope_theta": 10000.0, "rope_type": "default"} | (rope_scaling or {})
    hf_config = transformers.LlamaConfig(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        rope_parameters=rope,
        tie_word_embeddings=tied,
    )
    torch.manual_seed(0)
    reference = transformers.LlamaForCausalLM(hf_config).eval()
    ours = Llama(ModelConfig.from_hf(hf_config.to_dict()))
    ours.load_weights(_convert_weights(reference, tied))

    tokens = np.random.default_rng(0).integers(0, 97, size=50)
    with torch.no_grad():
        expected = reference(torch.tensor(tokens)[None]).logits[0].numpy()
    hidden = ours(mx.array(tokens), mx.arange(50), NoCache())

    np.testing.assert_allclose(np.array(ours.logits(hidden)), expected, atol=1e-4)


def _convert_weights(reference, tied: bool) -> list[tuple[str, mx.array]]:
    return [
        (name.removeprefix("model."), mx.array(value.numpy()))
        for name, value in reference.state_dict().items()
        if not (tied and name.startswith("lm_head"))
    ]
