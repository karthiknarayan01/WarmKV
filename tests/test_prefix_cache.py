import pytest
from helpers import expected_outputs, random_prompts

from warmkv.config import EngineConfig
from warmkv.engine import Engine
from warmkv.kv.prefix_cache import PrefixCachingAllocator, hash_blocks
from warmkv.sampling import SamplingParams

TOKENS = list(range(12))


def _fill(allocator, tokens) -> list[int]:
    blocks = allocator.allocate(len(tokens) // 4)
    allocator.remember(blocks, hash_blocks(tokens, 4))
    return blocks


def _find(allocator, tokens) -> list[int]:
    return allocator.find_prefix(hash_blocks(tokens, 4))


def test_finds_blocks_with_the_same_start():
    allocator = PrefixCachingAllocator(8)
    blocks = _fill(allocator, TOKENS)
    assert _find(allocator, TOKENS[:8] + [99, 99, 99, 99]) == blocks[:2]
    assert _find(allocator, [99, *TOKENS]) == []


def test_the_same_tokens_after_a_different_start_get_a_different_hash():
    first = hash_blocks([1, 1, 1, 1, 5, 6, 7, 8], 4)
    second = hash_blocks([2, 2, 2, 2, 5, 6, 7, 8], 4)
    assert first[1] != second[1]


def test_known_hashes_can_be_extended():
    assert hash_blocks(TOKENS, 4, hash_blocks(TOKENS[:4], 4)) == hash_blocks(TOKENS, 4)


def test_the_longest_unused_block_is_given_away_first():
    allocator = PrefixCachingAllocator(2)
    old, new = [1, 2, 3, 4], [5, 6, 7, 8]
    allocator.release(_fill(allocator, old))
    allocator.release(_fill(allocator, new))

    allocator.allocate(1)
    assert _find(allocator, old) == []
    assert len(_find(allocator, new)) == 1


def test_a_block_in_use_is_never_given_away():
    allocator = PrefixCachingAllocator(3)
    _fill(allocator, TOKENS)
    assert allocator.allocate(1) is None


@pytest.mark.parametrize("num_blocks", [20, 200])
def test_reuse_does_not_change_the_output(model, num_blocks):
    system_prompt = random_prompts(1, shortest=30, longest=30, seed=9)[0]
    prompts = [system_prompt + tail for tail in random_prompts(6, longest=10)]
    params = SamplingParams(max_tokens=12)
    engine = Engine(model, EngineConfig(num_blocks=num_blocks, block_size=4))

    for _ in range(2):
        assert engine.generate(prompts, params) == expected_outputs(model, prompts, params)
    assert engine._scheduler.num_reused_tokens > 6 * 28
    assert engine._allocator.num_available == num_blocks


def test_a_follow_up_question_reuses_the_first_answer(model):
    engine = Engine(model, EngineConfig(block_size=4))
    prompt = random_prompts(1, shortest=20, longest=20)[0]
    answer = engine.generate([prompt], SamplingParams(max_tokens=9))[0]

    engine.generate([prompt + answer + [1, 2, 3]], SamplingParams(max_tokens=1))
    assert engine._scheduler.num_reused_tokens == 28


def test_a_repeated_prompt_still_runs_at_least_one_token(model):
    engine = Engine(model, EngineConfig(block_size=4))
    prompt = random_prompts(1, shortest=16, longest=16)[0]
    params = SamplingParams(max_tokens=3)
    assert engine.generate([prompt], params) == engine.generate([prompt], params)
    assert engine._scheduler.num_reused_tokens == 12


def test_a_new_stretch_replaces_the_oldest_prompt():
    allocator = PrefixCachingAllocator(6)
    old, new = TOKENS, [n + 50 for n in TOKENS]
    allocator.release(_fill(allocator, old))
    allocator.release(_fill(allocator, new))
    allocator.allocate(3)
    assert _find(allocator, old) == []
    assert len(_find(allocator, new)) == 3


def test_a_moved_prompt_can_still_be_found():
    allocator = PrefixCachingAllocator(8)
    blocks = _fill(allocator, TOKENS)
    copies = allocator.allocate(3)
    allocator.release_moved(blocks, copies)
    assert _find(allocator, TOKENS) == copies
