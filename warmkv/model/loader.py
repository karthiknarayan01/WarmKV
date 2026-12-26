"""Load a Llama checkpoint from a folder or from the Hugging Face Hub."""

import json
from pathlib import Path

import mlx.core as mx
from huggingface_hub import snapshot_download

from warmkv.model.config import ModelConfig
from warmkv.model.llama import Llama
from warmkv.model.number_format import choose_format
from warmkv.model.quantization import prepare_for_quantized_checkpoint, quantize_weights

NEEDED_FILES = ["*.json", "*.safetensors", "*.jinja"]


def load_model(
    name_or_path: str, dtype: mx.Dtype | None = None, quantize_bits: int | None = None
) -> Llama:
    """Load a model ready for inference.

    `dtype` is the number format to run in. By default we take the one this chip is fast at.

    `quantize_bits` shrinks a full size checkpoint to 4 or 8 bits after loading. Leave it
    out for checkpoints that are already quantized.
    """
    folder = find_checkpoint(name_or_path)
    hf_config = json.loads((folder / "config.json").read_text())
    config = ModelConfig.from_hf(hf_config)
    model = Llama(config)

    weights = _read_weights(folder, config)
    if settings := hf_config.get("quantization"):
        prepare_for_quantized_checkpoint(model, settings, dict(weights))
    model.load_weights(weights)
    model.set_dtype(dtype or choose_format(saved_format=model.norm.weight.dtype))
    if quantize_bits:
        quantize_weights(model, quantize_bits)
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
    if config.num_experts:
        weights = _stack_experts(weights, config)
    if config.tie_word_embeddings:
        weights = {n: value for n, value in weights.items() if not n.startswith("lm_head")}
    return list(weights.items())


def _stack_experts(weights: dict[str, mx.array], config: ModelConfig) -> dict[str, mx.array]:
    """Mixtral saves each expert on its own. We need all experts of a layer in one array."""
    names = {"w1": "gate_proj", "w2": "down_proj", "w3": "up_proj"}
    for layer in range(config.num_layers):
        old, new = f"layers.{layer}.block_sparse_moe", f"layers.{layer}.mlp"
        weights[f"{new}.gate.weight"] = weights.pop(f"{old}.gate.weight")
        for old_name, new_name in names.items():
            weights[f"{new}.experts.{new_name}"] = mx.stack(
                [
                    weights.pop(f"{old}.experts.{expert}.{old_name}.weight")
                    for expert in range(config.num_experts)
                ]
            )
    return weights
