import mlx.core as mx

from warmkv.model.attention import NoCache
from warmkv.sampling import SamplingParams
from warmkv.simple_generator import generate_tokens

PROMPT = [5, 17, 42, 8, 23]


def test_cache_does_not_change_the_output(model):
    cached = list(generate_tokens(model, PROMPT, SamplingParams(max_tokens=12)))
    assert cached == _generate_without_cache(model, PROMPT, 12)


def test_stops_at_a_stop_token(model):
    full = list(generate_tokens(model, PROMPT, SamplingParams(max_tokens=12)))
    stop = full[3]
    short = list(
        generate_tokens(model, PROMPT, SamplingParams(max_tokens=12, stop_token_ids=[stop]))
    )
    assert short == full[: full.index(stop) + 1]


def _generate_without_cache(model, prompt: list[int], count: int) -> list[int]:
    """Read the whole sequence again for every token. Slow but clearly correct."""
    tokens = list(prompt)
    for _ in range(count):
        hidden = model(mx.array(tokens), mx.arange(len(tokens)), NoCache())
        tokens.append(mx.argmax(model.logits(hidden[-1])).item())
    return tokens[len(prompt) :]
