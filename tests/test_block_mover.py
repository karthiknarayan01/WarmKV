import pytest
from helpers import expected_outputs, random_prompts

from warmkv.config import EngineConfig
from warmkv.engine import Engine
from warmkv.kv.allocator import BlockAllocator
from warmkv.kv.paged import PagedKVCache
from warmkv.sampling import SamplingParams
from warmkv.sequence import Sequence

SAME_START = random_prompts(1, shortest=40, longest=40)[0]


def _prompts_with_the_same_start(count: int) -> list[list[int]]:
    return [SAME_START + end for end in random_prompts(count, shortest=5, longest=15)]


def test_finds_blocks_side_by_side_or_nothing():
    allocator = BlockAllocator(10)
    allocator.allocate(10)
    allocator.release([1, 2, 3, 6, 7])
    assert allocator.allocate_side_by_side(4) is None
    assert allocator.num_available == 5
    assert allocator.allocate_side_by_side(3) == [1, 2, 3]


@pytest.mark.parametrize("num_blocks", [120, 500])
def test_requests_with_the_same_start_read_in_place(model, monkeypatch, num_blocks):
    engine = Engine(model, EngineConfig(num_blocks=num_blocks, block_size=4))
    # The small pool is now full of old prompts.
    engine.generate(random_prompts(12, shortest=40, longest=50, seed=5), SamplingParams())
    prompts = _prompts_with_the_same_start(5)
    engine.generate(prompts[:1], SamplingParams(max_tokens=5))

    reads, read_slots = [], PagedKVCache.read_slots

    def watch(self, blocks, num_tokens):
        reads.append(read_slots(self, blocks, num_tokens))
        return reads[-1]

    monkeypatch.setattr(PagedKVCache, "read_slots", watch)
    params = SamplingParams(max_tokens=20)
    assert engine.generate(prompts[1:], params) == expected_outputs(
        model, prompts[1:], [params] * 4
    )
    assert reads and all(isinstance(slots, slice) for slots in reads)
    # They still did not have to read the shared part again.
    assert engine.stats()["reused_tokens"] >= 4 * 40


@pytest.mark.parametrize("num_blocks", [24, 40, 300])
@pytest.mark.parametrize("settings", [{}, {"overlap_steps": False}, {"max_guesses": 3}])
def test_moving_does_not_change_the_output(model, num_blocks, settings):
    prompts = _prompts_with_the_same_start(6)
    params = [SamplingParams(max_tokens=n) for n in (20, 3, 11, 17, 1, 8)]
    engine = Engine(model, EngineConfig(num_blocks=num_blocks, block_size=4, **settings))
    assert engine.generate(prompts, params) == expected_outputs(model, prompts, params)
    assert engine._allocator.num_available == num_blocks


def test_stays_in_place_if_there_is_no_gap(model):
    engine = Engine(model, EngineConfig(num_blocks=8, block_size=4))
    allocator = engine._allocator
    allocator.allocate(8)
    allocator.release([0, 2, 4])
    sequence = Sequence("a", [1], SamplingParams())
    sequence.blocks = scattered = allocator.allocate(3)
    engine._mover.tidy(sequence)
    assert sequence.blocks == scattered
    assert engine.stats()["moved_sequences"] == 0
