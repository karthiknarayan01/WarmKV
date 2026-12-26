import pytest

from warmkv.engine import Engine
from warmkv.pause.tool_names import find_tool_name
from warmkv.sampling import SamplingParams


@pytest.mark.parametrize(
    "reply, expected",
    [
        ('{"name": "run_tests", "parameters": {"path": "."}}', "run_tests"),
        ('Let me look.\n{"type": "function", "name" : "search"}', "search"),
        ("The answer is 42.", None),
    ],
)
def test_finds_the_tool_in_a_reply(reply, expected):
    assert find_tool_name(reply) == expected


def test_engine_looks_for_the_tool_when_the_agent_pauses(model):
    engine = Engine(model, find_tool=lambda reply: f"tool after {len(reply)} tokens")
    engine.add_request([1, 2, 3], SamplingParams(max_tokens=4), session_id="agent")
    while engine.has_work:
        engine.step()
    assert engine._sessions._sessions["agent"].tool_name == "tool after 4 tokens"
