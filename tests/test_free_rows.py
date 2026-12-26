import pytest
from helpers import expected_outputs, random_prompts

from warmkv.config import EngineConfig
from warmkv.engine import Engine
from warmkv.free_rows import count_free_rows, share_rows
from warmkv.sampling import SamplingParams
from warmkv.sequence import Sequence


@pytest.mark.parametrize(
    ("num_rows", "free"),
    [(1, 7), (5, 3), (8, 0), (9, 7), (16, 0), (17, 15), (32, 0), (33, 31), (512, 0)],
)
def test_counts_what_is_left_of_the_last_group(num_rows, free):
    assert count_free_rows(num_rows) == free


def test_replies_with_equal_chances_take_turns():
    assert share_rows(4, hit_rates=[0.5, 0.5, 0.5], wanted=[7, 7, 7]) == [2, 1, 1]


def test_a_reply_with_good_guesses_gets_more_rows():
    # The chances are 0.9, 0.81, 0.73, 0.66 for the first reply and 0.7, 0.49 for the second.
    assert share_rows(4, hit_rates=[0.9, 0.7], wanted=[7, 7]) == [3, 1]


def test_rows_stay_empty_if_nobody_has_a_guess():
    assert share_rows(5, hit_rates=[0.5, 0.5], wanted=[0, 2]) == [0, 2]


def test_learns_how_good_the_guesses_are():
    sequence = Sequence("a", [1], SamplingParams())
    assert sequence.guess_hit_rate == 0.5
    sequence.record_guesses(num_made=4, num_right=4)
    good = sequence.guess_hit_rate
    sequence.record_guesses(num_made=4, num_right=0)
    assert 0.5 < sequence.guess_hit_rate < good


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
        guess_in_free_rows=True,
    )
    engine = Engine(model, config)
    assert engine.generate(prompts, params) == expected_outputs(model, prompts, params)
    assert engine._allocator.num_available == num_blocks


def test_guesses_never_open_a_new_group(model):
    """Three replies leave five free rows. The guesses must fit in there."""
    engine = Engine(model, EngineConfig(max_guesses=7, guess_in_free_rows=True))
    for prompt in random_prompts(3, shortest=4, longest=6):
        engine.add_request(prompt * 3, SamplingParams(max_tokens=40))
    engine.step()  # Reads the prompts.
    num_rows = []
    for _ in range(12):
        batch = engine._scheduler.schedule()
        num_rows.append(sum(chunk.count + len(chunk.guesses) for chunk in batch))
        engine.step()
    assert max(num_rows) > 3
    assert max(num_rows) <= 8
    assert engine.num_accepted_guesses > 0
