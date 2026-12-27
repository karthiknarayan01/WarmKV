"""Does guessing make replies faster when several agents write at once?

Guessing helps when a reply repeats its prompt. So every agent gets a small code edit.
"""

import random
from statistics import median

import mlx.core as mx

from benchmarks.techniques import measure_engine
from warmkv.config import EngineConfig
from warmkv.model import Llama
from warmkv.sampling import SamplingParams

# With 8 replies a group of rows is full. There is no free row left to guess in.
REPLY_COUNTS = (1, 3, 5, 8)

WAYS_TO_GUESS = {
    "no guessing": {},
    "3 guesses each": {"max_guesses": 3},
    # The same limit as for fitted guesses. Then the only difference is how many we make.
    "7 guesses each": {"max_guesses": 7},
    "fitted guesses": {"max_guesses": 7, "fit_guesses": True},
}

# Every agent edits different code. Otherwise they would all be equally easy to guess.
THINGS = """
    user order invoice payment product review address coupon ticket message photo video
    playlist recipe calendar meeting contract employee salary vehicle flight hotel booking
    passenger patient lesson student exam library sensor battery printer
""".split()


def measure_guessing(
    model: Llama, encode_chat, reply_counts: tuple[int, ...] = REPLY_COUNTS, rounds: int = 5
) -> dict[str, dict]:
    """Try every way to guess with every number of replies. Do all of it several times.

    One run can be lucky. So we report the middle speed and also the lowest and the highest.
    """
    runs = {(count, way): [] for count in reply_counts for way in WAYS_TO_GUESS}
    for _ in range(rounds):
        # A laptop gets slower as it heats up. A new order each time spreads that evenly.
        for count, way in random.sample(list(runs), len(runs)):
            runs[count, way].append(_measure_once(model, encode_chat, count, way))
    return {
        f"{count} at once, {way}": summarize_speeds(speeds) for (count, way), speeds in runs.items()
    }


def _measure_once(model: Llama, encode_chat, num_replies: int, way: str) -> float:
    """Return how many reply tokens per second come out of all replies together."""
    params = SamplingParams(max_tokens=300)
    requests = [(encode_chat(ask_for_an_edit(thing)), params) for thing in THINGS[:num_replies]]
    config = EngineConfig(num_blocks=512, **WAYS_TO_GUESS[way])
    speed = measure_engine(model, requests, config)["reply_tokens_per_second"]
    # Give the KV pool back before the next engine creates its own.
    mx.clear_cache()
    return speed


def ask_for_an_edit(thing: str) -> list[dict]:
    code = "\n".join(
        f"def {action}_{thing}(path):\n"
        f"    with open(path) as file:\n"
        f"        return {action}(file, kind={thing!r})\n"
        for action in ("load", "check", "count", "print", "export", "archive")
    )
    question = f"Add a one line docstring to every function. Reply with only the code.\n\n{code}"
    return [{"role": "user", "content": question}]


def summarize_speeds(speeds: list[float]) -> dict[str, float]:
    return {"middle": median(speeds), "lowest": min(speeds), "highest": max(speeds)}
