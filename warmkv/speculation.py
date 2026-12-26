"""Guess the next few tokens and check all guesses in one model pass.

Making one token means reading all the weights once. Checking five guesses also means
reading them once. So every correct guess is almost free.
"""

import mlx.core as mx

from warmkv.sampling import SamplingParams, filtered_logits


def guess_from_history(tokens: list[int], max_guesses: int, ngram_size: int = 3) -> list[int]:
    """Guess that the text repeats itself.

    Find the last place where the final `ngram_size` tokens appeared before. Return what
    came after them. This costs nothing and works well when the model edits code, quotes a
    document or fills in JSON.
    """
    ending = tokens[-ngram_size:]
    if max_guesses < 1 or len(tokens) <= ngram_size:
        return []
    for start in range(len(tokens) - ngram_size - 1, -1, -1):
        if tokens[start] == ending[0] and tokens[start : start + ngram_size] == ending:
            follow = start + ngram_size
            return tokens[follow : follow + max_guesses]
    return []


def check_guesses(
    logits: mx.array, guesses: mx.array, params: list[SamplingParams]
) -> tuple[mx.array, mx.array]:
    """Decide for every row if its guess is accepted and what to use if it is not.

    Row i holds the model's scores for the token that guess i tries to predict. Returns
    (accepted, replacement). The output has exactly the same distribution as normal
    sampling. A guess with probability p is kept with probability p. If it is rejected we
    sample from the remaining tokens.
    """
    best = mx.argmax(logits, axis=-1)
    greedy_accepted = best == guesses
    if all(p.temperature == 0 for p in params):
        return greedy_accepted, best

    allowed = filtered_logits(logits, params)
    guess_column = guesses[:, None]
    chance = mx.take_along_axis(mx.softmax(allowed, axis=-1), guess_column, axis=-1)[:, 0]
    accepted = mx.random.uniform(shape=chance.shape) < chance
    without_guess = mx.put_along_axis(allowed, guess_column, mx.array(-mx.inf), axis=-1)
    replacement = mx.random.categorical(without_guess)

    is_greedy = mx.array([p.temperature == 0 for p in params])
    return (
        mx.where(is_greedy, greedy_accepted, accepted),
        mx.where(is_greedy, best, replacement),
    )
