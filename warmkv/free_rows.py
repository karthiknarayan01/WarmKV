"""Put guesses in rows that the GPU computes anyway.

A step has one row for every token it reads. MLX multiplies 4-bit weights with a whole group
of rows at a time. A group has 8, 16 or 32 rows. If there are fewer then it fills the rest with
zeros and throws the results away. A guess in such a row needs no extra pass over the weights.

    5 replies:   A  B  C  D  E  0  0  0      three rows are wasted
    now:         A  B  C  D  E  A' A" C'     three guesses take their place
"""


def count_free_rows(num_rows: int) -> int:
    """How many rows fit in the last group next to the ones we have.

    With one or two rows MLX does not use groups yet. Guessing moves us to a group of 8. So we
    count all of its rows even though they are not entirely free in that case.
    """
    for group in (8, 16):
        if num_rows <= group:
            return group - num_rows
    return -num_rows % 32


def share_rows(num_free: int, hit_rates: list[float], wanted: list[int]) -> list[int]:
    """Decide how many guesses each reply may make.

    `hit_rates` says how often the guesses of each reply are right. `wanted` says how many
    guesses each reply has. A guess only counts if all guesses before it are right too. So the
    chance for the third one is the hit rate to the power of 3. Every row goes to the guess
    with the best chance.
    """
    shares = [0] * len(wanted)
    for _ in range(min(num_free, sum(wanted))):
        unserved = [i for i, share in enumerate(shares) if share < wanted[i]]
        best = max(unserved, key=lambda i: hit_rates[i] ** (shares[i] + 1))
        shares[best] += 1
    return shares
