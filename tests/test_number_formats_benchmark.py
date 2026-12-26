import json
from pathlib import Path

import mlx.core as mx
import pytest
from checkpoints import save_checkpoint
from conftest import tiny_config

from benchmarks import number_formats, servers
from benchmarks.number_formats import PROMPTS, bfloat16_copy
from warmkv.model import Llama
from warmkv.model.quantization import quantize_weights


@pytest.fixture
def checkpoint(tmp_path) -> Path:
    model = Llama(tiny_config(vocab_size=256))
    model.set_dtype(mx.float16)
    quantize_weights(model, 4)
    save_checkpoint(model, tmp_path / "model", quantization={"bits": 4, "group_size": 64})
    return tmp_path / "model"


def test_the_copy_is_in_bfloat16_and_goes_away(checkpoint, tmp_path):
    original = mx.load(str(checkpoint / "model.safetensors"))
    with bfloat16_copy(str(checkpoint), tmp_path / "out") as folder:
        copy = mx.load(f"{folder}/model.safetensors")
        assert json.loads(Path(folder, "config.json").read_text())["torch_dtype"] == "bfloat16"
        assert {v.dtype for v in copy.values()} == {mx.uint32, mx.bfloat16}
        for name, value in original.items():
            if value.dtype == mx.uint32:
                assert mx.array_equal(copy[name], value).item()
    assert not Path(folder).exists()


def test_each_pair_differs_only_in_the_format(checkpoint, monkeypatch):
    monkeypatch.setattr(servers, "find_vllm", lambda: "vllm")
    monkeypatch.setattr(number_formats, "find_vllm", lambda: "vllm")
    ours, ours_forced, vllm, vllm_float16 = number_formats._servers(str(checkpoint), PROMPTS, 1.0)
    assert ours_forced.command == [*ours.command, "--dtype", "bfloat16"]
    assert vllm_float16.command == [*vllm.command, "--dtype", "float16"]
