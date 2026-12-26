import pytest
from helpers import expected_outputs, random_prompts

from warmkv.config import EngineConfig
from warmkv.engine import Engine
from warmkv.guess_budget import share_guesses
from warmkv.kv.paged import PagedKVCache
from warmkv.model_runner import ModelRunner
from warmkv.sampling import SamplingParams
from warmkv.sequence import Sequence
from warmkv.step_times import measure_step_times

# Steps take the same time up to 8 rows. Then they take twice as long.
JUMP_AFTER_8 = [0.0] + [1.0] * 8 + [2.0] * 8


def test_fills_the_rows_that_cost_nothing():
    shares = share_guesses(5, 5, JUMP_AFTER_8, hit_rates=[0.5] * 5, wanted=[7] * 5)
    assert sum(shares) == 3


def test_pays_for_more_rows_if_the_guesses_are_good():
    good = share_guesses(8, 8, JUMP_AFTER_8, hit_rates=[1.0] * 8, wanted=[7] * 8)
    assert sum(good) == 0  # Twice the tokens for twice the time is no gain.
    cheaper = [0.0] + [1.0] * 8 + [1.5] * 8
    assert sum(share_guesses(8, 8, cheaper, [1.0] * 8, wanted=[7] * 8)) == 8
    assert sum(share_guesses(8, 8, cheaper, [0.2] * 8, wanted=[7] * 8)) == 0


def test_a_reply_with_good_guesses_gets_more():
    # The chances are 0.9, 0.81, 0.73 for the first reply and 0.7, 0.49 for the second.
    assert share_guesses(2, 2, [0.0] + [1.0] * 6, [0.9, 0.7], wanted=[7, 7]) == [3, 1]


def test_makes_no_guesses_in_a_step_that_reads_a_prompt():
    assert share_guesses(500, 1, JUMP_AFTER_8, hit_rates=[1.0, 1.0], wanted=[7, 0]) == [0, 0]


def test_learns_from_guesses_it_did_not_try():
    sequence = Sequence("a", [1], SamplingParams())
    sequence.guesses = [5, 6, 7]
    sequence.learn_from([5])
    assert sequence.guess_hit_rate == pytest.approx(0.55)
    sequence.learn_from([9])
    assert sequence.guess_hit_rate == pytest.approx(0.495)


@pytest.mark.parametrize("num_blocks", [5, 200])
def test_times_steps_even_with_a_small_pool(model, num_blocks):
    cache = PagedKVCache(model.config, num_blocks, 4, model.norm.weight.dtype)
    times = measure_step_times(ModelRunner(model, cache), num_blocks, 4, rounds=1)
    assert len(times) == 1 + min(32, num_blocks)
    assert all(seconds > 0 for seconds in times[1:])


@pytest.mark.parametrize("num_blocks", [14, 200])
@pytest.mark.parametrize("max_batch_tokens", [9, 512])
def test_does_not_change_the_output(model, num_blocks, max_batch_tokens):
    prompts = [prompt * 3 for prompt in random_prompts(4, shortest=3, longest=6)]
    params = [SamplingParams(max_tokens=n) for n in (25, 1, 18, 7)]
    config = EngineConfig(
        num_blocks=num_blocks,
        block_size=4,
        max_batch_tokens=max_batch_tokens,
        max_guesses=7,
        fit_guesses=True,
    )
    engine = Engine(model, config)
    assert engine.generate(prompts, params) == expected_outputs(model, prompts, params)
    assert engine._allocator.num_available == num_blocks


def test_guesses_stop_where_steps_get_slow(model, monkeypatch):
    """Three replies leave five cheap rows. The guesses must fit in there."""
    monkeypatch.setattr("warmkv.engine.measure_step_times", lambda *_: JUMP_AFTER_8)
    engine = Engine(model, EngineConfig(max_guesses=7, fit_guesses=True))
    for prompt in random_prompts(3, shortest=4, longest=6):
        engine.add_request(prompt * 3, SamplingParams(max_tokens=40))
    num_rows, build = [], engine._runner.build

    def count_rows(batch, previous):
        num_rows.append(sum(chunk.count + len(chunk.guesses) for chunk in batch))
        return build(batch, previous)

    monkeypatch.setattr(engine._runner, "build", count_rows)
    while engine.has_work:
        engine.step()
    # The first step reads the prompts.
    assert 3 < max(num_rows[1:]) <= 8
    assert engine.num_accepted_guesses > 0
