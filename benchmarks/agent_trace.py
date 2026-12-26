"""A made-up day of work for several agents.

The trace is fixed before anything runs. So every server gets exactly the same prompts and
the same pauses.
"""

import itertools
import random
from collections.abc import Callable
from dataclasses import dataclass, replace
from pydoc_data.topics import topics

# Usual run time in seconds of the tools our agents call. Most are quick and some are slow.
TOOL_SECONDS = {"read_file": 0.3, "search": 1.5, "fetch_page": 4.0, "run_tests": 15.0}


@dataclass(frozen=True)
class TraceSettings:
    num_agents: int = 10
    num_turns: int = 5
    system_prompt_tokens: int = 600
    # Each agent starts with a task of a different size.
    first_prompt_tokens: tuple[int, int] = (1500, 4500)
    tool_result_tokens: tuple[int, int] = (150, 900)
    reply_tokens: tuple[int, int] = (40, 120)
    seed: int = 0

    @property
    def longest_history(self) -> int:
        """The most tokens one agent can ever have."""
        per_turn = self.tool_result_tokens[1] + self.reply_tokens[1]
        first = self.system_prompt_tokens + self.first_prompt_tokens[1]
        return first + self.num_turns * per_turn


@dataclass(frozen=True)
class Turn:
    """One request of an agent and the tool call that follows it."""

    prompt: list[int]
    reply_tokens: int
    tool_name: str
    tool_seconds: float


def build_trace(
    settings: TraceSettings, encode: Callable[[str], list[int]]
) -> dict[str, list[Turn]]:
    """Return the turns of every agent. `encode` turns text into tokens."""
    rng = random.Random(settings.seed)
    text = _endless_text(rng, encode)
    system_prompt = _take(text, settings.system_prompt_tokens)
    return {
        f"agent-{i}": _build_agent(settings, rng, text, system_prompt)
        for i in range(settings.num_agents)
    }


def _build_agent(settings: TraceSettings, rng, text, system_prompt: list[int]) -> list[Turn]:
    history = system_prompt + _take(text, rng.randint(*settings.first_prompt_tokens))
    turns = []
    for _ in range(settings.num_turns):
        tool_name = rng.choice(list(TOOL_SECONDS))
        turn = Turn(
            prompt=list(history),
            reply_tokens=rng.randint(*settings.reply_tokens),
            tool_name=tool_name,
            # The same tool can be a bit faster or slower each time.
            tool_seconds=TOOL_SECONDS[tool_name] * rng.lognormvariate(0, 0.4),
        )
        turns.append(turn)
        # The next prompt has a reply that we made up. The model's real reply would differ
        # between servers. Then they would no longer do the same work.
        reply = _take(text, turn.reply_tokens)
        history += reply + _take(text, rng.randint(*settings.tool_result_tokens))
    turns[-1] = replace(turns[-1], tool_seconds=0.0)  # Nothing comes after the last turn.
    return turns


def _endless_text(rng: random.Random, encode: Callable[[str], list[int]]):
    """Real English text. Every Python comes with its own language manual."""
    pages = [topics[name] for name in sorted(topics) if len(topics[name]) > 500]
    while True:
        yield from encode(rng.choice(pages))


def _take(tokens, count: int) -> list[int]:
    return list(itertools.islice(tokens, count))
