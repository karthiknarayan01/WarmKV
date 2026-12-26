"""Play several agents that call tools between their requests."""

import random

from helpers import random_prompts

from warmkv.engine import Engine
from warmkv.sampling import SamplingParams

PARAMS = SamplingParams(max_tokens=6)


def run_agents(engine: Engine, num_agents: int = 5, num_turns: int = 4) -> dict[str, list]:
    """Run every agent through all its turns. Returns (prompt, output) for each turn.

    After each reply the agent waits for its tool. Meanwhile other agents run. Then it sends
    its whole history again with a tool result at the end.
    """
    rng = random.Random(1)
    history = {
        f"agent-{i}": prompt
        for i, prompt in enumerate(random_prompts(num_agents, shortest=20, longest=30))
    }
    turns = {name: [] for name in history}
    ready = list(history)
    while ready or engine.has_work:
        # Only some agents come back at the same time. The rest stay paused.
        for name in ready[:2]:
            prompt = history[name]
            engine.add_request(prompt, PARAMS, f"{name}/{len(turns[name])}", session_id=name)
            turns[name].append((list(prompt), []))
        ready = ready[2:]
        for new in engine.step():
            name = new.request_id.split("/")[0]
            turns[name][-1][1].append(new.token)
            if new.finish_reason:
                tool_result = [rng.randrange(97) for _ in range(rng.randint(3, 12))]
                history[name] = turns[name][-1][0] + turns[name][-1][1] + tool_result
                if len(turns[name]) < num_turns:
                    ready.append(name)
    return turns
