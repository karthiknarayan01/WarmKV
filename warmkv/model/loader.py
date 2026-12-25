"""Load a Llama checkpoint from a folder or from the Hugging Face Hub."""

import json
from pathlib import Path

import mlx.core as mx
from huggingface_hub import snapshot_download

from warmkv.model.config import ModelConfig
from warmkv.model.llama import Llama

NEEDED_FILES = ["*.json", "*.safetensors", "*.jinja"]


def load_model(name_or_path: str, dtype: mx.Dtype = mx.float16) -> Llama:
    """Load a model ready for inference.

    `dtype` defaults to float16 because M1 and M2 chips have no hardware support for
    bfloat16, which is what most Llama checkpoints are saved in.
    """
    folder = find_checkpoint(name_or_path)
    config = ModelConfig.from_hf(json.loads((folder / "config.json").read_text()))
    model = Llama(config)

    weights = _read_weights(folder, config)
    model.load_weights(weights)
    model.set_dtype(dtype)
    mx.eval(model.parameters())
    return model


def find_checkpoint(name_or_path: str) -> Path:
    """Return the local folder of a checkpoint. Downloads it first if needed."""
    if Path(name_or_path).is_dir():
        return Path(name_or_path)
    return Path(snapshot_download(name_or_path, allow_patterns=NEEDED_FILES))


def _read_weights(folder: Path, config: ModelConfig) -> list[tuple[str, mx.array]]:
    files = sorted(folder.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No .safetensors files in {folder}")

    weights = {}
    for file in files:
        for name, value in mx.load(str(file)).items():
            weights[name.removeprefix("model.")] = value

    # Some old checkpoints store the rotation speeds. We compute those ourselves.
    weights = {name: value for name, value in weights.items() if "rotary_emb" not in name}
    if config.tie_word_embeddings:
        weights = {n: value for n, value in weights.items() if not n.startswith("lm_head")}
    return list(weights.items())
