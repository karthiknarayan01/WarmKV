"""Decide how many guesses are worth their time on this machine.

A guess makes a step a little longer. How much depends on the chip and on the model. On an
M1 Pro the fourth row costs almost nothing but the ninth row costs a lot. So we time the steps
when the engine starts. Then we compare what we gain with what we pay:

    speed = tokens we expect from the step / time the step takes
"""


def share_guesses(
    num_rows: int,
    num_replies: int,
    step_times: list[float],
    hit_rates: list[float],
    wanted: list[int],
) -> list[int]:
    """Return how many guesses each reply may make so that the speed is as high as possible.

    `num_rows` is the size of the step without guesses. `step_times[n]` is the time for a step
    with n rows. `hit_rates` says how often the guesses of each reply are right. `wanted` says
    how many guesses each reply has.

    A guess only counts if all guesses before it are right too. So the chance for the third
    one is the hit rate to the power of 3. We add the guess with the best chance first and
    remember where the speed was highest.
    """
    shares = [0] * len(wanted)
    if num_rows >= len(step_times):
        return shares  # This step reads a prompt. It is too big to be in our list.
    best_shares, expected_tokens = shares.copy(), float(num_replies)
    best_speed = expected_tokens / step_times[num_rows]
    for rows in range(num_rows + 1, len(step_times)):
        unserved = [i for i, share in enumerate(shares) if share < wanted[i]]
        if not unserved:
            break
        chances = {i: hit_rates[i] ** (shares[i] + 1) for i in unserved}
        likeliest = max(chances, key=chances.get)
        shares[likeliest] += 1
        expected_tokens += chances[likeliest]
        speed = expected_tokens / step_times[rows]
        if speed > best_speed:
            best_shares, best_speed = shares.copy(), speed
    return best_shares
