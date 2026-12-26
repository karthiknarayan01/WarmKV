import mlx.core as mx
import pytest

from warmkv.sampling import SamplingParams
from warmkv.speculation import check_guesses, guess_from_history

SCORES = mx.log(mx.array([0.5, 0.3, 0.15, 0.05]))


def test_guesses_what_followed_last_time():
    tokens = [1, 2, 3, 4, 5, 6, 9, 1, 2, 3]
    assert guess_from_history(tokens, max_guesses=3) == [4, 5, 6]


def test_uses_the_most_recent_match():
    tokens = [1, 2, 3, 7, 1, 2, 3, 8, 1, 2, 3]
    assert guess_from_history(tokens, max_guesses=1) == [8]


@pytest.mark.parametrize("tokens", [[], [1, 2, 3], [1, 2, 3, 4, 5, 6]])
def test_no_guess_without_repetition(tokens):
    assert guess_from_history(tokens, max_guesses=4) == []


def test_greedy_accepts_only_the_best_token():
    logits = mx.broadcast_to(SCORES, (2, 4))
    accepted, replacement = check_guesses(logits, mx.array([0, 1]), [SamplingParams()] * 2)
    assert accepted.tolist() == [True, False]
    assert replacement.tolist() == [0, 0]


@pytest.mark.parametrize("guess", [0, 1, 3])
def test_guessing_does_not_change_the_probabilities(guess):
    mx.random.seed(0)
    rows = 40000
    accepted, replacement = check_guesses(
        mx.broadcast_to(SCORES, (rows, 4)),
        mx.full((rows,), guess),
        [SamplingParams(temperature=1)] * rows,
    )
    result = mx.where(accepted, guess, replacement)
    shares = [(result == token).sum().item() / rows for token in range(4)]
    assert shares == pytest.approx([0.5, 0.3, 0.15, 0.05], abs=0.015)
