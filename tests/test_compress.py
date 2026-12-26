import mlx.core as mx
import pytest
from helpers import random_prompts

from warmkv.config import EngineConfig
from warmkv.engine import Engine
from warmkv.kv.snapshot import KVSnapshot
from warmkv.pause.compress import PackedKV
from warmkv.sampling import SamplingParams


def _random_snapshot(num_tokens: int, head_dim: int = 128) -> KVSnapshot:
    mx.random.seed(0)
    shape = (8, num_tokens, head_dim)
    return KVSnapshot(
        [mx.random.normal(shape).astype(mx.float16)], [mx.random.normal(shape).astype(mx.float16)]
    )


@pytest.mark.parametrize("bits, times_smaller, allowed_error", [(8, 1.88, 0.01), (4, 3.55, 0.12)])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_values_come_back_almost_the_same(bits, times_smaller, allowed_error, head_dim):
    original = _random_snapshot(512, head_dim)
    packed = PackedKV.pack(original, bits)
    assert original.num_bytes / packed.as_snapshot.num_bytes == pytest.approx(
        times_smaller, abs=0.05
    )

    for before, after in zip(original.values, packed.unpack().values, strict=True):
        error = mx.linalg.norm(after - before) / mx.linalg.norm(before)
        assert error.item() < allowed_error


def test_a_paused_agent_shrinks_when_memory_is_needed(model):
    engine = _engine(model)
    _pause_an_agent(engine)
    available_before = engine._allocator.num_available

    engine._sessions.make_room(num_blocks=30)
    session = engine._sessions._sessions["agent"]
    assert session.stash is not None
    assert engine._allocator.num_available > available_before + 10


def test_the_agent_continues_from_the_compressed_cache(model):
    engine = _engine(model)
    prompt, reply = _pause_an_agent(engine)
    engine._sessions.make_room(num_blocks=30)

    engine.add_request(prompt + reply + [1, 2, 3], SamplingParams(max_tokens=4), session_id="agent")
    engine.step()
    assert engine._scheduler.num_reused_tokens >= len(prompt)


def test_compressed_caches_are_dropped_if_memory_is_still_short(model):
    engine = _engine(model)
    _pause_an_agent(engine)
    engine._sessions.make_room(num_blocks=30)
    engine._sessions.make_room(num_blocks=40)
    assert engine._allocator.num_available == 40


def _engine(model) -> Engine:
    config = EngineConfig(
        num_blocks=40, block_size=4, pause_approach="compress", prefix_caching=False
    )
    return Engine(model, config)


def _pause_an_agent(engine) -> tuple[list[int], list[int]]:
    prompt = random_prompts(1, shortest=80, longest=80)[0]
    engine.add_request(prompt, SamplingParams(max_tokens=10), session_id="agent")
    reply = []
    while engine.has_work:
        reply += [new.token for new in engine.step()]
    return prompt, reply
