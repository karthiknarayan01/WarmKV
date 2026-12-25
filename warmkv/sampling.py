"""Pick the next token from the model's scores."""

from dataclasses import dataclass, field

import mlx.core as mx


@dataclass(frozen=True)
class SamplingParams:
    """How one request wants its tokens picked.

    `temperature` 0 always takes the best token. Higher values add variety.
    `top_p` keeps only the most likely tokens that together reach this probability.
    """

    max_tokens: int = 128
    temperature: float = 0.0
    top_p: float = 1.0
    stop_token_ids: list[int] = field(default_factory=list)
    ignore_eos: bool = False

    def __post_init__(self):
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        if self.temperature < 0:
            raise ValueError("temperature cannot be negative")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be above 0 and at most 1")


def sample(logits: mx.array, params: list[SamplingParams]) -> mx.array:
    """Pick one token per row. Every row can use different settings."""
    greedy = mx.argmax(logits, axis=-1)
    if all(p.temperature == 0 for p in params):
        return greedy

    random = mx.random.categorical(filtered_logits(logits, params))
    is_greedy = mx.array([p.temperature == 0 for p in params])
    return mx.where(is_greedy, greedy, random)


def filtered_logits(logits: mx.array, params: list[SamplingParams]) -> mx.array:
    """Apply temperature and top_p. Tokens that are not allowed get a score of -inf."""
    # Greedy rows get temperature 1 here so we never divide by zero.
    temperatures = mx.array([p.temperature or 1.0 for p in params])[:, None]
    logits = logits.astype(mx.float32) / temperatures
    if all(p.top_p == 1.0 for p in params):
        return logits
    return _keep_top_p(logits, mx.array([p.top_p for p in params])[:, None])


def _keep_top_p(logits: mx.array, top_p: mx.array) -> mx.array:
    best_first = mx.argsort(-logits, axis=-1)
    probs = mx.take_along_axis(mx.softmax(logits, axis=-1), best_first, axis=-1)
    # Compare with the total before each token. This way the best token always stays.
    total_before = mx.cumsum(probs, axis=-1) - probs
    keep_sorted = total_before < top_p
    keep = mx.put_along_axis(mx.zeros_like(keep_sorted), best_first, keep_sorted, axis=-1)
    return mx.where(keep, logits, -mx.inf)
