import mlx.core as mx
import pytest
from checkpoints import save_checkpoint
from conftest import tiny_config

from warmkv.model import Llama
from warmkv.model.attention import NoCache
from warmkv.model.loader import load_model
from warmkv.tokenizer import StreamingDecoder, Tokenizer


@pytest.fixture
def checkpoint(tmp_path):
    model = Llama(tiny_config(vocab_size=256, eos_token_ids=[7, 8]))
    save_checkpoint(model, tmp_path)
    return model, tmp_path


def test_loaded_model_gives_the_same_scores(checkpoint):
    original, folder = checkpoint
    loaded = load_model(str(folder), dtype=mx.float32)

    tokens, positions = mx.array([1, 2, 3]), mx.arange(3)
    expected = original.logits(original(tokens, positions, NoCache()))
    actual = loaded.logits(loaded(tokens, positions, NoCache()))

    assert mx.allclose(actual, expected, atol=1e-5).item()
    assert loaded.config.eos_token_ids == [7, 8]


def test_weights_become_float16_by_default(checkpoint):
    _, folder = checkpoint
    assert load_model(str(folder)).embed_tokens.weight.dtype == mx.float16


def test_missing_weights_fail_loudly(checkpoint):
    _, folder = checkpoint
    (folder / "model.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="safetensors"):
        load_model(str(folder))


def test_chat_template_leaves_room_for_the_reply(checkpoint):
    tokenizer = Tokenizer(str(checkpoint[1]))
    tokens = tokenizer.encode_chat([{"role": "user", "content": "hi"}])
    assert tokenizer.decode(tokens) == "[user]hi[assistant]"


def test_streaming_never_prints_half_a_character(checkpoint):
    tokenizer = Tokenizer(str(checkpoint[1]))
    text = "hi 🦙 there"
    decoder = StreamingDecoder(tokenizer)
    pieces = [decoder.add(token) for token in tokenizer.encode(text)]

    assert "".join(pieces) == text
    assert "🦙" in pieces
