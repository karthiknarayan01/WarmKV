from helpers import expected_outputs, random_prompts

from warmkv.config import EngineConfig
from warmkv.engine import Engine
from warmkv.sampling import SamplingParams

# Each request ends up needing 6 blocks. Three of them do not fit in 10.
TIGHT = EngineConfig(num_blocks=10, block_size=4)
PARAMS = SamplingParams(max_tokens=16)


def test_output_is_the_same_when_memory_runs_out(model):
    prompts = random_prompts(3, shortest=8, longest=8)
    engine = Engine(model, TIGHT)
    assert engine.generate(prompts, PARAMS) == expected_outputs(model, prompts, PARAMS)
    assert engine._scheduler.num_preemptions > 0


def test_the_oldest_request_is_never_the_one_pushed_out(model):
    engine = Engine(model, TIGHT)
    for name, prompt in zip("abc", random_prompts(3, shortest=8, longest=8), strict=True):
        engine.add_request(prompt, PARAMS, name)

    finished = []
    while engine.has_work:
        finished += [new.request_id for new in engine.step() if new.finish_reason]
    assert finished == ["a", "b", "c"]


def test_more_requests_start_when_blocks_are_not_reserved_up_front(model):
    engine = Engine(model, TIGHT)
    for prompt in random_prompts(3, shortest=8, longest=8):
        engine.add_request(prompt, PARAMS)
    engine.step()
    assert len(engine._scheduler.running) == 3
