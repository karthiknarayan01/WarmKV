import pytest
from helpers import expected_outputs, random_prompts

from warmkv.config import EngineConfig
from warmkv.engine import Engine
from warmkv.sampling import SamplingParams


@pytest.mark.parametrize("max_batch_tokens", [5, 16, 33, 512])
def test_chunk_size_does_not_change_the_output(model, max_batch_tokens):
    prompts = random_prompts(6, longest=60)
    params = SamplingParams(max_tokens=10)
    engine = Engine(model, EngineConfig(max_batch_tokens=max_batch_tokens))
    assert engine.generate(prompts, params) == expected_outputs(model, prompts, params)


def test_a_long_prompt_does_not_stall_a_running_reply(model):
    engine = Engine(model, EngineConfig(max_batch_tokens=8, overlap_steps=False))
    engine.add_request([1, 2, 3], SamplingParams(max_tokens=20), "talking")
    engine.step()
    engine.add_request([4] * 50, SamplingParams(max_tokens=1), "long prompt")

    # The long prompt needs 8 steps. The running reply gets a token in each of them.
    for _ in range(7):
        assert [new.request_id for new in engine.step()] == ["talking"]
    assert [new.request_id for new in engine.step()] == ["talking", "long prompt"]


def test_a_step_never_goes_over_the_budget(model):
    engine = Engine(model, EngineConfig(max_batch_tokens=16))
    for prompt in random_prompts(5, shortest=20, longest=40):
        engine.add_request(prompt, SamplingParams(max_tokens=4))

    schedule = engine._scheduler.schedule
    sizes = []

    def recording_schedule():
        batch = schedule()
        sizes.append(sum(chunk.count for chunk in batch))
        return batch

    engine._scheduler.schedule = recording_schedule
    while engine.has_work:
        engine.step()
    assert max(sizes) == 16
