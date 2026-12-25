import pytest
from helpers import expected_outputs, random_prompts

from warmkv.config import EngineConfig
from warmkv.engine import Engine
from warmkv.sampling import SamplingParams


def test_batching_does_not_change_the_output(model):
    prompts = random_prompts(8)
    params = [SamplingParams(max_tokens=n) for n in (3, 20, 7, 12, 1, 9, 16, 5)]
    engine = Engine(model, EngineConfig(max_batch_tokens=64))
    assert engine.generate(prompts, params) == expected_outputs(model, prompts, params)


def test_a_new_request_joins_while_others_are_running(model):
    engine = Engine(model, EngineConfig(overlap_steps=False))
    engine.add_request([1, 2, 3], SamplingParams(max_tokens=10), "first")
    engine.step()
    engine.add_request([4, 5], SamplingParams(max_tokens=2), "second")

    ids = [new.request_id for new in engine.step()]
    assert ids == ["first", "second"]


def test_a_finished_request_leaves_right_away(model):
    engine = Engine(model, EngineConfig(overlap_steps=False))
    engine.add_request([1, 2, 3], SamplingParams(max_tokens=10), "long")
    engine.add_request([4, 5], SamplingParams(max_tokens=1), "short")

    assert [new.finish_reason for new in engine.step()] == [None, "length"]
    assert [new.request_id for new in engine.step()] == ["long"]


def test_all_blocks_come_back(model):
    engine = Engine(model, EngineConfig(num_blocks=16, block_size=4))
    engine.generate(random_prompts(6, longest=20), SamplingParams(max_tokens=8))
    assert engine._allocator.num_available == 16


def test_a_request_that_can_never_fit_is_rejected(model):
    engine = Engine(model, EngineConfig(num_blocks=2, block_size=4))
    with pytest.raises(ValueError, match="KV blocks"):
        engine.add_request([1] * 8, SamplingParams(max_tokens=1))
