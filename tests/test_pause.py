"""These tests run for every approach."""

import pytest
from agents import PARAMS, run_agents
from helpers import expected_outputs, random_prompts

from warmkv.config import EngineConfig
from warmkv.engine import Engine
from warmkv.pause.factory import APPROACHES

# Compression changes the numbers a little. So its output is allowed to differ.
EXACT = [name for name in APPROACHES if name != "compress"]


def make_engine(model, approach: str, **changes) -> Engine:
    settings = dict(num_blocks=200, block_size=4, max_batch_tokens=16, adaptive_may_compress=False)
    return Engine(model, EngineConfig(**(settings | changes), pause_approach=approach))


@pytest.mark.parametrize("overlap", [True, False])
@pytest.mark.parametrize("num_blocks", [22, 40, 200])
@pytest.mark.parametrize("approach", EXACT)
def test_pausing_does_not_change_the_output(model, approach, num_blocks, overlap):
    engine = make_engine(model, approach, num_blocks=num_blocks, overlap_steps=overlap)
    for turns in run_agents(engine).values():
        prompts, outputs = zip(*turns, strict=True)
        assert list(outputs) == expected_outputs(model, prompts, PARAMS)


@pytest.mark.parametrize("num_blocks", [22, 40, 200])
@pytest.mark.parametrize("approach", APPROACHES)
def test_every_agent_finishes_and_all_memory_comes_back(model, approach, num_blocks):
    engine = make_engine(model, approach, num_blocks=num_blocks, adaptive_may_compress=True)
    turns = run_agents(engine)
    assert all(len(output) == PARAMS.max_tokens for t in turns.values() for _, output in t)

    while engine._sessions.drop_oldest():
        pass
    assert engine._allocator.num_available == num_blocks


@pytest.mark.parametrize("approach", EXACT)
def test_an_agent_that_edits_its_history_gets_the_right_answer(model, approach):
    engine = make_engine(model, approach, prefix_caching=False)
    prompt = random_prompts(1, shortest=30, longest=30)[0]
    _run_turn(engine, prompt)

    edited = prompt[:17] + [1, 2, 3] + prompt[20:]
    assert _run_turn(engine, edited) == expected_outputs(model, [edited], PARAMS)[0]


def test_an_unknown_approach_is_rejected(model):
    with pytest.raises(ValueError, match="Pick from: keep"):
        make_engine(model, "nonsense")


def test_kept_agents_continue_without_reading_their_history_again(model):
    engine = make_engine(model, "keep", prefix_caching=False)
    prompt = random_prompts(1, shortest=30, longest=30)[0]
    reply = _run_turn(engine, prompt)
    _run_turn(engine, prompt + reply + [1, 2, 3])
    # Everything up to the end of the reply was still there.
    assert engine._scheduler.num_reused_tokens >= len(prompt + reply) - 1


def test_dropped_agents_free_their_memory_at_once(model):
    engine = make_engine(model, "drop")
    _run_turn(engine, random_prompts(1, shortest=30, longest=30)[0])
    assert len(engine._sessions) == 1
    assert engine._allocator.num_available == 200


def _run_turn(engine: Engine, prompt: list[int], session_id: str = "agent") -> list[int]:
    engine.add_request(prompt, PARAMS, session_id=session_id)
    output = []
    while engine.has_work:
        output += [new.token for new in engine.step()]
    return output
