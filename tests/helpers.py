"""Shared pieces for engine tests."""

import random

from warmkv.sampling import SamplingParams
from warmkv.simple_generator import generate_tokens


def random_prompts(count: int, shortest: int = 3, longest: int = 40, seed: int = 0):
    rng = random.Random(seed)
    lengths = [rng.randint(shortest, longest) for _ in range(count)]
    return [[rng.randrange(97) for _ in range(length)] for length in lengths]


def expected_outputs(model, prompts, params: SamplingParams | list[SamplingParams]):
    """What each prompt should produce. Runs them alone with the simple generator."""
    if isinstance(params, SamplingParams):
        params = [params] * len(prompts)
    return [
        list(generate_tokens(model, prompt, p)) for prompt, p in zip(prompts, params, strict=True)
    ]
