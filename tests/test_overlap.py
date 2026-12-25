import mlx.core as mx
import pytest
from helpers import expected_outputs, random_prompts

from warmkv.config import EngineConfig
from warmkv.engine import Engine
from warmkv.model_runner import ModelStep
from warmkv.sampling import SamplingParams


@pytest.mark.parametrize("overlap", [True, False])
@pytest.mark.parametrize("num_blocks", [12, 200])
def test_overlap_does_not_change_the_output(model, overlap, num_blocks):
    prompts = random_prompts(6, longest=20)
    params = [SamplingParams(max_tokens=n) for n in (9, 1, 14, 2, 7, 20)]
    config = EngineConfig(
        num_blocks=num_blocks, block_size=4, max_batch_tokens=24, overlap_steps=overlap
    )
    engine = Engine(model, config)

    assert engine.generate(prompts, params) == expected_outputs(model, prompts, params)
    assert engine._allocator.num_available == num_blocks


def test_nothing_is_returned_after_a_stop_token(model):
    prompt = random_prompts(1)[0]
    full = expected_outputs(model, [prompt], SamplingParams(max_tokens=12))[0]
    params = SamplingParams(max_tokens=12, stop_token_ids=[full[4]])
    # The engine only notices the stop after it has started one more step.
    assert Engine(model).generate([prompt], params) == [full[: full.index(full[4]) + 1]]


@pytest.mark.parametrize("overlap", [True, False])
def test_the_cache_is_updated_in_place(model, overlap):
    engine = Engine(model, EngineConfig(num_blocks=20000, overlap_steps=overlap))
    one_layer = engine._runner._cache.keys[0].nbytes
    engine.add_request([1, 2, 3], SamplingParams(max_tokens=30))
    engine.step()
    engine.step()

    before = mx.get_active_memory()
    mx.reset_peak_memory()
    while engine.has_work:
        engine.step()
    assert mx.get_peak_memory() - before < one_layer / 10


def test_a_step_is_built_early_but_submitted_late(model, monkeypatch):
    """On a Mac GPU the cache is copied if a step starts before the last one is done."""
    events = []
    for name in ("start", "wait"):
        original = getattr(ModelStep, name)
        monkeypatch.setattr(
            ModelStep, name, lambda step, n=name, f=original: (events.append(n), f(step))
        )

    engine = Engine(model)
    engine.generate([[1, 2, 3]], SamplingParams(max_tokens=3))
    assert events == ["start", "wait", "start", "wait", "start", "wait"]
