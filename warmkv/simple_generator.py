"""Generate text for one request at a time.

This is the plain way to run a model. The engine is compared against it, both for
correct output and for speed.
"""

from collections.abc import Iterator

import mlx.core as mx

from warmkv.kv.contiguous import ContiguousKVCache
from warmkv.model import Llama
from warmkv.sampling import SamplingParams, sample


def generate_tokens(model: Llama, prompt: list[int], params: SamplingParams) -> Iterator[int]:
    """Yield tokens one by one until a stop token or `max_tokens`."""
    stop_tokens = set(params.stop_token_ids)
    if not params.ignore_eos:
        stop_tokens |= set(model.config.eos_token_ids)
    cache = ContiguousKVCache(model.config.num_layers)

    # The first pass reads the whole prompt. Each later pass reads one new token.
    next_input, position = prompt, 0
    for _ in range(params.max_tokens):
        token = _run_model(model, cache, next_input, position, params)
        yield token
        if token in stop_tokens:
            return
        position += len(next_input)
        next_input = [token]


def _run_model(model, cache, tokens: list[int], position: int, params: SamplingParams) -> int:
    positions = mx.arange(position, position + len(tokens))
    hidden = model(mx.array(tokens), positions, cache)
    return sample(model.logits(hidden[-1:]), [params]).item()
