"""The shape of a Llama model, read from a Hugging Face config.json."""

from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    rope_scaling: dict | None = None
    tie_word_embeddings: bool = False
    eos_token_ids: list[int] = field(default_factory=list)
    # Only used by mixture of experts models. 0 experts means a normal MLP.
    num_experts: int = 0
    num_experts_per_token: int = 0

    @classmethod
    def from_hf(cls, hf: dict) -> "ModelConfig":
        """Build a config from the dictionary stored in a Hugging Face config.json."""
        num_heads = hf["num_attention_heads"]
        rope_theta, rope_scaling = _read_rope_settings(hf)
        return cls(
            vocab_size=hf["vocab_size"],
            hidden_size=hf["hidden_size"],
            intermediate_size=hf["intermediate_size"],
            num_layers=hf["num_hidden_layers"],
            num_heads=num_heads,
            num_kv_heads=hf.get("num_key_value_heads") or num_heads,
            head_dim=hf.get("head_dim") or hf["hidden_size"] // num_heads,
            norm_eps=hf.get("rms_norm_eps", 1e-5),
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            tie_word_embeddings=hf.get("tie_word_embeddings", False),
            eos_token_ids=_as_list(hf.get("eos_token_id")),
            num_experts=hf.get("num_local_experts") or 0,
            num_experts_per_token=hf.get("num_experts_per_tok") or 0,
        )


def _read_rope_settings(hf: dict) -> tuple[float, dict | None]:
    """Return (theta, scaling). Newer configs keep both inside `rope_parameters`."""
    settings = hf.get("rope_parameters") or hf.get("rope_scaling") or {}
    theta = hf.get("rope_theta") or settings.get("rope_theta") or 10000.0
    rope_type = settings.get("rope_type") or settings.get("type") or "default"
    if rope_type == "default":
        return theta, None
    if rope_type != "llama3":
        raise ValueError(f"Unsupported RoPE type: {rope_type}")
    return theta, settings


def _as_list(value) -> list[int]:
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]
