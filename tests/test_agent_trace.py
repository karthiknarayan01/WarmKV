import pytest

from benchmarks.agent_trace import TraceSettings, build_trace

SETTINGS = TraceSettings(num_agents=4, num_turns=3)


@pytest.fixture(scope="module")
def trace():
    return build_trace(SETTINGS, encode=lambda text: list(text.encode()))


def test_every_prompt_continues_the_one_before(trace):
    for turns in trace.values():
        for before, after in zip(turns, turns[1:], strict=False):
            assert after.prompt[: len(before.prompt)] == before.prompt
            assert len(after.prompt) > len(before.prompt)


def test_agents_share_only_the_system_prompt(trace):
    first, second = (turns[0].prompt for turns in list(trace.values())[:2])
    assert first[:600] == second[:600]
    assert first[600:1000] != second[600:1000]


def test_no_agent_gets_longer_than_promised(trace):
    longest = max(len(turn.prompt) + turn.reply_tokens for t in trace.values() for turn in t)
    assert longest <= SETTINGS.longest_history


def test_the_same_seed_gives_the_same_trace(trace):
    again = build_trace(SETTINGS, encode=lambda text: list(text.encode()))
    assert again == trace
