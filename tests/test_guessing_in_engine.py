from collections import Counter

import mlx.core as mx
import pytest
from helpers import expected_outputs, random_prompts

from warmkv.config import EngineConfig
from warmkv.engine import Engine
from warmkv.sampling import SamplingParams


@pytest.mark.parametrize("num_blocks", [14, 200])
@pytest.mark.parametrize("max_batch_tokens", [9, 512])
def test_guessing_does_not_change_the_output(model, num_blocks, max_batch_tokens):
    # A repeated prompt gives the guesser plenty to work with. Some guesses are wrong.
    prompts = [prompt * 3 for prompt in random_prompts(4, shortest=3, longest=6)]
    params = [SamplingParams(max_tokens=n) for n in (25, 1, 18, 7)]
    config = EngineConfig(
        num_blocks=num_blocks, block_size=4, max_batch_tokens=max_batch_tokens, max_guesses=4
    )
    engine = Engine(model, config)
    assert engine.generate(prompts, params) == expected_outputs(model, prompts, params)
    assert engine._allocator.num_available == num_blocks


def test_right_guesses_save_steps(model):
    engine = Engine(model, EngineConfig(max_guesses=4))
    engine.add_request([1, 2, 3], SamplingParams(max_tokens=60))
    steps = 0
    while engine.has_work:
        engine.step()
        steps += 1
    assert engine.num_accepted_guesses > 0
    assert steps == 60 - engine.num_accepted_guesses


def test_stops_in_the_middle_of_accepted_guesses(model):
    prompt = [1, 2, 3]
    full = expected_outputs(model, [prompt], SamplingParams(max_tokens=40))[0]
    stop = full[20]
    params = SamplingParams(max_tokens=40, stop_token_ids=[stop])
    engine = Engine(model, EngineConfig(max_guesses=6))
    assert engine.generate([prompt], params) == [full[: full.index(stop) + 1]]


def test_random_sampling_keeps_its_probabilities(model):
    """Compare the second token over many runs with and without guessing."""
    prompt = [4, 5, 6, 7, 4, 5, 6]
    params = SamplingParams(max_tokens=2, temperature=0.4)

    def count_second_tokens(max_guesses: int) -> Counter:
        mx.random.seed(0)
        config = EngineConfig(num_blocks=4096, max_guesses=max_guesses, max_running=256)
        outputs = Engine(model, config).generate([prompt] * 3000, params)
        return Counter(second for _, second in outputs)

    plain, guessed = count_second_tokens(0), count_second_tokens(3)
    for token, count in plain.most_common(3):
        assert guessed[token] == pytest.approx(count, abs=5 * count**0.5)
