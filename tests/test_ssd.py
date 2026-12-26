import mlx.core as mx
import pytest
from helpers import expected_outputs, random_prompts

from warmkv.config import EngineConfig
from warmkv.engine import Engine
from warmkv.sampling import SamplingParams

PARAMS = SamplingParams(max_tokens=10)


@pytest.fixture
def engine(model, tmp_path):
    config = EngineConfig(
        num_blocks=40,
        block_size=4,
        pause_approach="ssd",
        ssd_folder=str(tmp_path),
        prefix_caching=False,
    )
    return Engine(model, config)


def test_a_saved_agent_uses_no_memory_and_loses_nothing(model, engine, tmp_path):
    prompt, reply = _pause_an_agent(engine)
    engine._sessions.make_room(num_blocks=40)
    session = _session(engine)
    session.stash.wait_until_written()
    assert engine._allocator.num_available == 40
    assert len(list(tmp_path.glob("*/*.kv"))) == 1

    follow_up = prompt + reply + [1, 2, 3]
    assert _run(engine, follow_up) == expected_outputs(model, [follow_up], PARAMS)[0]
    assert engine._scheduler.num_reused_tokens >= len(prompt + reply) - 1


def test_others_run_while_one_agent_waits_for_the_disk(engine, monkeypatch):
    prompt, reply = _pause_an_agent(engine)
    engine._sessions.make_room(num_blocks=40)
    monkeypatch.setattr(_session(engine).stash, "is_ready", lambda: False)

    engine.add_request(prompt + reply + [1], PARAMS, "agent", session_id="agent")
    engine.add_request([1, 2, 3], SamplingParams(max_tokens=2), "other")
    for _ in range(4):
        engine.step()
    assert [s.request_id for s in engine._scheduler.waiting] == ["agent"]


@pytest.mark.parametrize("damage", ["delete the file", "cut the file short"])
def test_a_broken_file_only_costs_time(model, engine, tmp_path, damage):
    prompt, reply = _pause_an_agent(engine)
    engine._sessions.make_room(num_blocks=40)
    _session(engine).stash.wait_until_written()
    file = next(tmp_path.glob("*/*.kv"))
    file.unlink() if damage == "delete the file" else file.write_bytes(b"oops")

    follow_up = prompt + reply + [1, 2, 3]
    assert _run(engine, follow_up) == expected_outputs(model, [follow_up], PARAMS)[0]


def test_the_oldest_file_goes_when_the_disk_limit_is_reached(engine):
    snapshot = engine._runner._cache.copy_out([0, 1], start=0, end=8)
    approach = engine._sessions._approach
    engine.config.ssd_limit_gb = 2.5 * snapshot.num_bytes / 1e9

    first, second, third = (approach.save(snapshot) for _ in range(3))
    assert [first.is_lost, second.is_lost, third.is_lost] == [True, False, False]
    assert first.load() is None
    assert mx.array_equal(third.load().keys[0], snapshot.keys[0]).item()


def _session(engine):
    return engine._sessions._sessions["agent"]


def _pause_an_agent(engine) -> tuple[list[int], list[int]]:
    prompt = random_prompts(1, shortest=80, longest=80)[0]
    return prompt, _run(engine, prompt)


def _run(engine, prompt: list[int]) -> list[int]:
    engine.add_request(prompt, PARAMS, session_id="agent")
    output = []
    while engine.has_work:
        output += [new.token for new in engine.step()]
    return output
